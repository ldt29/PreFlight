"""Generic DEV harness for public v1.4 point fallback; no oracle imports.

Same implementation/task-independent prompts for RoboCasa XR1 and RC365.
External registration controls seed/task/resource release. No held-out mode.
"""
import argparse,copy,hashlib,json,pathlib,time
import numpy as np


def main(*,agent_class=None,design_label='v1.4 point fallback'):
    p=argparse.ArgumentParser()
    for name in ('output','model','task','profile'):p.add_argument('--'+name,required=True)
    p.add_argument('--port',type=int,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--layout',type=int,default=11);p.add_argument('--style',type=int,default=11)
    p.add_argument('--arm',choices=('VLA_only','stack_off','observation_guidance','candidate_no_feedback','candidate_feedback'),required=True)
    p.add_argument('--segmentation-device',default='cpu');p.add_argument('--review-model',default='gpt-6.1-terra');p.add_argument('--strength',type=float,default=2.)
    a=p.parse_args();out=pathlib.Path(a.output);out.mkdir(exist_ok=False)
    from xr1_renderer_lifetime import install
    events=[];install(events,expected_sources=json.loads(pathlib.Path(a.profile).read_text())['source_sha256'])
    from core import CAMERAS,STATE_KEYS,EpisodeEnd,_history
    from planner import Planner
    from xr1_dataeval_task_agent import Client,TelemetryEpisodeBackend
    from xr1_v14_point_agent import PointAgent
    RuntimeAgent=agent_class or PointAgent
    from robocasa.utils.env_utils import convert_action
    from robocasa.utils.dataset_registry_utils import get_task_horizon
    import gymnasium as gym,robocasa
    client=None;env=None;backend=None;actor=None;chunks=guided_chunks=changed_steps=0
    action_digest=hashlib.sha256();native_digest=hashlib.sha256();started=time.time()
    def emit(name,row):
        with (out/name).open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
    try:
        env=gym.make('robocasa/'+a.task,split='pretrain',seed=7,camera_depths=[True]*3)
        obs,_=env.reset(seed=a.seed);initial={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in obs.items() if k.startswith(('video.','state.'))}
        instruction=str(obs['annotation.human.task_description']);client=Client(a.port,a.model,out)
        backend=TelemetryEpisodeBackend(env,convert_action,client,obs,a.task,a.seed,get_task_horizon(a.task),'H')
        # Host metadata only; no private geometry is supplied to the agent.
        sim=env.unwrapped.env.sim;extent=float(sim.model.stat.extent);clip=(float(sim.model.vis.map.znear)*extent,float(sim.model.vis.map.zfar)*extent)
        if a.arm!='VLA_only':
            planner=None if a.arm=='stack_off' else Planner(out/'planner',effort='high',max_calls=128,token_cap=15000000,model=a.review_model)
            actor=RuntimeAgent(out/'agent',instruction,planner,clip_m=clip,horizon=get_task_horizon(a.task),strength=0. if a.arm=='stack_off' else a.strength,
                             candidate_visible=a.arm!='observation_guidance',feedback_visible=a.arm=='candidate_feedback',**({'segmentation_device':a.segmentation_device} if agent_class is not None else {}))
        first_native=None
        while not backend.ended:
            step=backend.steps;seed=a.seed*1000003+step
            def query(context=None):
                action=np.asarray(client.infer(_history(backend.states),{k:_history(q) for k,q in backend.images.items()},instruction,action_noise_seed=seed,
                    action_chunk_length=16,memory_episode_id=a.task+':'+str(a.seed),memory_control_step=step,memory_reset=not backend._native_started,
                    memory_history_frames=0,video_frame_indices=tuple(max(0,step-(3-i)*2) for i in range(4)),**({'guide_context':context} if context else {})),dtype=np.float32)
                metadata=(client.inner.client.last_metadata or {}).get('guide') or {}
                return action,metadata
            native,_=query();native_ref=hashlib.sha256(native.tobytes()).hexdigest();first_native=first_native or native_ref
            row=client.public_candidate_records[-1];bound={k:row[k] for k in ['noise_seed','candidate_sha256','state_sha256','image_sha256','frame_indices','control_step','candidate','public_state_history']}
            native_digest.update(json.dumps(bound,sort_keys=True,separators=(',',':')).encode())
            source={k:np.array(backend.obs[k],copy=True) for k in (*CAMERAS.values(),*STATE_KEYS,*(v+'_depth' for v in CAMERAS.values())) if k in backend.obs}
            selection=actor.select(source,step,native,seed,query,closed=bool(backend.gripper),holding=False) if actor else None
            selected=selection.selected if selection else native
            backend._native_started=True;issued=[];consumed=changed=0
            try:
                for i in range(16):
                    action=selection.guard.choose(backend.obs,selected[i],native[i],i,backend.steps,closed=bool(backend.gripper),holding=False) if selection and selection.guard else selected[i]
                    issued.append(np.array(action,dtype=np.float32,copy=True));before=backend.steps
                    try:backend.step(action)
                    finally:
                        if backend.steps==before+1:
                            action_digest.update(issued[-1].tobytes());consumed+=1;different=bool(np.any(issued[-1]!=native[i]));changed+=different
                            emit('actions.jsonl',{'step':before,'action':issued[-1].tolist(),'native':native[i].tolist(),'changed':different,'mode':'absolute_point' if different else 'none'})
            except EpisodeEnd:pass
            if actor:actor.record_consumed(selection,source,backend.obs,issued,consumed,source_step=step)
            emit('chunks.jsonl',{'step':step,'consumed_steps':consumed,'issued_steps':len(issued),'changed_steps':changed,
                 'mode':'absolute_point' if changed else 'none','native_ref':native_ref,'decision_reason':selection.record['reason'] if selection else 'native',
                 'execution_guard':selection.guard.events if selection and selection.guard else []})
            chunks+=1;guided_chunks+=changed>0;changed_steps+=changed
        result={'label':'Registered 3-episode composite task coverage '+design_label+'; observational DEV, not official50','arm':a.arm,'task':a.task,'seed':a.seed,'layout':int(env.unwrapped.env.layout_id),'style':int(env.unwrapped.env.style_id),'environment_split':'pretrain','constructor_seed':7,
                'initial_hashes':initial,'first_native_ref':first_native,'actions_sha256':action_digest.hexdigest(),'native_queries_sha256':native_digest.hexdigest(),
                'score':backend.score_after_episode(),'steps':backend.steps,'chunks':chunks,'guided_chunks':guided_chunks,'guided_chunk_share':guided_chunks/max(1,chunks),
                'consumed_changed_steps':changed_steps,'strength':a.strength if actor and a.arm!='stack_off' else 0.,'elapsed_seconds':time.time()-started,
                'agent_metrics':actor.metrics() if actor else {'agent_calls':0,'agent_failed_calls':0,'agent_call_failure_rate':None,'scope':'No agent calls; N/A'},
                'scope':'Only public RGB-D/robot state to agent, scorer after episode only. Sim only; no independent IK/collision. Comparison disabled after offline gate failure; common-version integration required.'}
        with (out/'result.json').open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
        print(json.dumps({k:result[k] for k in ('task','seed','arm','score','guided_chunks','consumed_changed_steps','agent_metrics')}),flush=True)
    finally:
        if backend is not None:
            for row in backend.public_step_records:emit('public_robot_steps.jsonl',row)
        if client is not None:
            for row in client.public_candidate_records:emit('public_candidates.jsonl',row)
            client.close()
        if env is not None:env.close()
        with (out/'renderer_cleanup.json').open('x') as f:json.dump(events,f,indent=2)


if __name__=='__main__':
    from xr1_v15_point_agent import WhichPointAgent
    main(agent_class=WhichPointAgent,design_label='frozen 0eb crop atlas')
