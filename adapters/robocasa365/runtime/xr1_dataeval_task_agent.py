"""DEV-only fixed-layout full RoboCasa native-XR1 pilot; agent never sees scorer."""
import os,sys,types,pathlib,json,hashlib,argparse,time
import numpy as np
import gymnasium as gym,robocasa,mibot
m=types.ModuleType("mibot.data");m.__path__=[str(pathlib.Path(mibot.__file__).parent/"data")];sys.modules["mibot.data"]=m
import entry
from core import EpisodeBackend,EpisodeEnd
import planner
from xr1_planner_host import configure as configure_planner_host
configure_planner_host(planner)
from agent1_runtime import Agent1
from robocasa.utils.env_utils import convert_action
from robocasa.utils.dataset_registry_utils import get_task_horizon

class TelemetryEpisodeBackend(EpisodeBackend):
 def __init__(self,*args,**kwargs):
  self.public_step_records=[]
  super().__init__(*args,**kwargs)
 # Record adapter receipt of each policy-visible observation; no scorer data.
 def _record_obs(self):
  super()._record_obs();self.observation_received_monotonic_s=time.monotonic()
 def vla_chunk(self,*args,**kwargs):
  if 'state.robot_joint_position' in self.obs:
   from xr1_joint_sensor_contract import proprioception_record
   row=proprioception_record(self.obs,self.steps)
   with (self.client.out/'joint_proprio.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
  if self.agent1 is not None:self.agent1.observation_received_monotonic_s=self.observation_received_monotonic_s
  return super().vla_chunk(*args,**kwargs)
 def step(self,action):
  from xr1_public_trace import state,step_record
  before_step=self.steps;before=state(self.obs)
  try:return super().step(action)
  finally:self.public_step_records.append(step_record(action,before_step,self.steps,before,self.obs))

class ObservationBoundClient:
 def __init__(self,inner):self.inner=inner;self.current_id=None
 def __getattr__(self,key):return getattr(self.inner,key)
 def __call__(self,**payload):
  if self.current_id is not None:payload["waypoint_observation_id"]=self.current_id
  return self.inner(**payload)
 def infer_payload(self,payload):
  payload=dict(payload)
  if self.current_id is not None:payload["waypoint_observation_id"]=self.current_id
  return self.inner.infer_payload(payload)

class Client:
 def __init__(self,port,model,out,diagnostic_vla_delay_s=0.,diagnostic_cv_shadow=False):
  self.inner=entry.EvalClient(model_path=model,host="127.0.0.1",port=port,robot_type="robocasa365",crop_ratio=.95,video_fps=20.)
  self.inner.client=ObservationBoundClient(self.inner.client)
  self.out=out;self.calls=0;self.public_candidate_records=[];self.diagnostic_vla_delay_s=diagnostic_vla_delay_s;self.diagnostic_cv_shadow=diagnostic_cv_shadow;self.diagnostic_gray={}
  if diagnostic_cv_shadow:import cv2
 def begin_episode(self):pass
 def infer(self,states,videos,instruction,**kw):
  from xr1_waypoint_runtime import observation_id
  from xr1_dev_frames import save_frames
  frame_files=save_frames(self.out/'policy_frames',self.calls,videos)
  guide=kw.get("guide_context") or {}
  if guide.get('kind')=='relative_candidate_edit':
   current=np.ascontiguousarray(states[-1],dtype=np.float32)
   if hashlib.sha256(current.tobytes()).hexdigest()!=guide.get('public_state_ref') or not np.array_equal(current,np.asarray(guide.get('public_state14'),dtype=np.float32)):raise ValueError('relative_public_state_before_processor_mismatch')
  self.inner.client.current_id=observation_id({k:np.asarray(v)[-1] for k,v in videos.items()},kw.get("memory_control_step")) if guide.get("kind") in ("agent_waypoints", "relative_candidate_edit") else None
  action=np.asarray(self.inner.infer(states,videos,instruction,**kw),dtype=np.float32)
  if action.shape!=(16,12) or not np.isfinite(action).all():raise ValueError("invalid candidate")
  row={"call":self.calls,"noise_seed":kw.get("action_noise_seed"),"candidate_shape":list(action.shape),"candidate_sha256":hashlib.sha256(action.tobytes()).hexdigest(),"candidate_min":float(action.min()),"candidate_max":float(action.max()),"state_sha256":hashlib.sha256(np.ascontiguousarray(states).tobytes()).hexdigest(),"image_sha256":{k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in videos.items()},"frame_files":frame_files,"frame_indices":kw.get("video_frame_indices"),"guided_request":kw.get("guide_context") is not None,"server_guide":(self.inner.client.last_metadata or {}).get("guide")}
  from xr1_public_trace import candidate_record
  self.public_candidate_records.append(candidate_record(row,action,states,kw.get('memory_control_step'),instruction=instruction,inference_options=kw))
  with (self.out/"candidates.jsonl").open("a") as f:f.write(json.dumps(row,allow_nan=False)+"\n");f.flush();os.fsync(f.fileno())
  if self.diagnostic_cv_shadow:
   from xr1_cv_shadow import observe
   self.diagnostic_gray=observe(videos,self.diagnostic_gray)
  self.calls+=1
  if self.diagnostic_vla_delay_s:time.sleep(self.diagnostic_vla_delay_s)
  return action
 def close(self):self.inner.close()

def main():
 p=argparse.ArgumentParser();p.add_argument("--split",choices=("DEV","HELDOUT"),default="DEV");p.add_argument("--output",required=True);p.add_argument("--model",required=True);p.add_argument("--port",type=int,required=True);p.add_argument("--task",required=True);p.add_argument("--seed",type=int,required=True);p.add_argument("--layout",type=int,default=11);p.add_argument("--style",type=int,default=11);p.add_argument("--arm",choices=("VLA_only","observation_guidance","candidate_no_feedback","candidate_feedback"),default="candidate_feedback");p.add_argument("--diagnostic-vla-delay-s",type=float,default=0.);p.add_argument("--diagnostic-cv-shadow",action='store_true');p.add_argument('--diagnostic-mock-planner',action='store_true');p.add_argument('--diagnostic-no-overlay',action='store_true');p.add_argument('--diagnostic-no-decision',action='store_true');p.add_argument('--diagnostic-no-feedback-instrumentation',action='store_true');p.add_argument('--diagnostic-mock-feedback',action='store_true');p.add_argument('--planner-effort',choices=('low','high'),default='high');p.add_argument('--guidance-condition',choices=('absolute_waypoints','relative_candidate_edit'),default='absolute_waypoints');p.add_argument('--diagnostic-joint-proprio',action='store_true');a=p.parse_args();
 if not 0.<=a.diagnostic_vla_delay_s<=15. or ((a.diagnostic_vla_delay_s or a.diagnostic_cv_shadow) and a.arm!='VLA_only'):raise ValueError('invalid VLA diagnostic')
 if a.diagnostic_mock_planner and (a.arm!='candidate_feedback' or a.diagnostic_vla_delay_s or a.diagnostic_cv_shadow):raise ValueError('invalid mock planner diagnostic')
 if (a.diagnostic_no_overlay or a.diagnostic_no_decision) and not a.diagnostic_mock_planner:raise ValueError('agent ablation requires mock planner')
 if a.diagnostic_no_decision and a.diagnostic_no_overlay:raise ValueError('ablate one operation at a time')
 if a.diagnostic_no_feedback_instrumentation and not a.diagnostic_no_decision:raise ValueError('feedback ablation requires no-decision diagnostic')
 if a.diagnostic_mock_feedback and (not a.diagnostic_no_decision or a.diagnostic_no_feedback_instrumentation):raise ValueError('mock feedback requires feedback-enabled no-decision diagnostic')
 if a.diagnostic_no_decision:
  from xr1_mock_planner_diagnostic import no_decision
  Agent1.decision=no_decision
 if a.diagnostic_no_overlay:
  import xr1_candidate_overlay
  xr1_candidate_overlay.overlay=lambda rgb,*args,**kwargs:(np.asarray(rgb).copy(),[])
 from robocasa_task_config import validate_config
 validate_config(a.task,a.seed,a.layout,a.style);out=pathlib.Path(a.output);out.mkdir(exist_ok=False,parents=True)
 seed=a.seed;task=a.task;client=None;env=None;isolated=None;backend=None;renderer_cleanup_events=[]
 try:
  if a.diagnostic_mock_planner:
   from xr1_mock_planner_diagnostic import MockUnavailablePlanner
   isolated=MockUnavailablePlanner()
  elif a.arm!="VLA_only":
   from xr1_planner_isolation import IsolatedPlanner
   isolated=IsolatedPlanner(effort=a.planner_effort)
  if a.diagnostic_joint_proprio:
   if a.arm!='VLA_only':raise ValueError('joint proprio diagnostic is VLA only')
   from robocasa.wrappers import gym_wrapper
   from xr1_joint_sensor_contract import instrument_converter
   gym_wrapper.PandaOmronKeyConverter=instrument_converter(gym_wrapper.PandaOmronKeyConverter)
  from xr1_renderer_lifetime import install as install_renderer_cleanup
  renderer_profile_config=json.loads(pathlib.Path(__file__).with_name('xr1_renderer_lifetime_profile.json').read_text())
  renderer_profile_status=install_renderer_cleanup(renderer_cleanup_events,expected_sources=renderer_profile_config['source_sha256'])
  with (out/'renderer_lifetime_profile.json').open('x') as f:json.dump(renderer_profile_status,f,indent=2)
  env=gym.make("robocasa/"+task,split=None,layout_ids=a.layout,style_ids=a.style,seed=seed,camera_depths=[True,True,True])
  obs,_=env.reset(seed=seed);initial={k:hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k,v in obs.items() if k.startswith("video.") or k.startswith("state.")};client=Client(a.port,a.model,out,diagnostic_vla_delay_s=a.diagnostic_vla_delay_s,diagnostic_cv_shadow=a.diagnostic_cv_shadow);backend=TelemetryEpisodeBackend(env,convert_action,client,obs,task,seed,get_task_horizon(task),"H");instruction=str(obs["annotation.human.task_description"]);sim=env.unwrapped.env.sim;extent=float(sim.model.stat.extent);near=float(sim.model.vis.map.znear)*extent;far=float(sim.model.vis.map.zfar)*extent;backend.agent1=None if a.arm=="VLA_only" else Agent1(out/"agent1",instruction,policy_feedback=a.guidance_condition=="relative_candidate_edit" or a.arm in ("candidate_no_feedback","candidate_feedback"),use_feedback=a.arm=="candidate_feedback",camera_clip=(near,far),planner_instance=isolated,episode_horizon=get_task_horizon(task),guidance_condition=a.guidance_condition,candidate_visible=a.arm!="observation_guidance" if a.guidance_condition=="relative_candidate_edit" else True)
  if a.diagnostic_no_feedback_instrumentation:backend.agent1.policy_feedback=False
  if a.diagnostic_mock_feedback:
   from xr1_mock_planner_diagnostic import MockFeedbackMemory
   backend.agent1.feedback=MockFeedbackMemory()
  try:
   while not backend.ended:backend.vla_chunk(instruction)
  except EpisodeEnd:pass
  from xr1_public_trace import write as write_public_trace
  write_public_trace(out/'public_trace',backend.public_step_records,client.public_candidate_records,backend.obs)
  with (out/'renderer_cleanup_events.json').open('x') as f:json.dump(renderer_cleanup_events,f,indent=2)
  result={"status":"episode_complete","arm":a.arm,"task":task,"seed":seed,"layout":a.layout,"style":a.style,"split":a.split,"environment_split":None,"horizon":get_task_horizon(task),"steps":backend.steps,"score":backend.score_after_episode(),"initial_observation_sha256":initial,"candidate_calls":client.calls,"diagnostic_vla_delay_s":a.diagnostic_vla_delay_s,"diagnostic_cv_shadow":a.diagnostic_cv_shadow,"diagnostic_mock_planner":a.diagnostic_mock_planner,"diagnostic_no_overlay":a.diagnostic_no_overlay,"diagnostic_no_decision":a.diagnostic_no_decision,"diagnostic_no_feedback_instrumentation":a.diagnostic_no_feedback_instrumentation,"diagnostic_mock_feedback":a.diagnostic_mock_feedback,"diagnostic_joint_proprio":a.diagnostic_joint_proprio,"planner_effort":a.planner_effort if a.arm!="VLA_only" else None,"guidance_condition":a.guidance_condition if a.arm!="VLA_only" else "native","attention":"eager","scope":"DEV fixed-layout episode, not original pretrain distribution or parity to FlashAttention; agent additionally receives simulated camera depth; single-view surface hypothesis, candidate and feedback"}
  result.update(agent_pipeline='native' if a.arm=='VLA_only' else 'candidate_first_relative' if a.guidance_condition=='relative_candidate_edit' else 'legacy_absolute',
                candidate_visible_to_agent=a.arm in ('candidate_no_feedback','candidate_feedback'),
                feedback_visible_to_agent=a.arm=='candidate_feedback',
                structured_evidence_contract=a.guidance_condition=='relative_candidate_edit' and a.arm!='VLA_only',
                canonical_contract_recording=True,
                canonical_recording_scope='All-arm raw public candidate/action/state/consumption receipts with deterministic offline canonical mapping; not a runtime trust-policy or freeze-conformance assertion.')
  with (out/"result.json").open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
  print(json.dumps(result),flush=True)
 finally:
  if not (out/'renderer_cleanup_events.json').exists():
   with (out/'renderer_cleanup_events.json').open('x') as f:json.dump(renderer_cleanup_events,f,indent=2)
  if backend is not None and client is not None and not (out/'public_trace').exists():
   from xr1_public_trace import write as write_public_trace
   write_public_trace(out/'public_trace',backend.public_step_records,client.public_candidate_records,backend.obs)
  if client is not None:client.close()
  if env is not None:env.close()
  if isolated is not None:isolated.close()
if __name__=="__main__":main()
