"""DEV G2 study on additional tasks using RGB-grounded plane-point memory."""
import argparse,base64,io,json,os,time,sys,hashlib
from pathlib import Path
from urllib.request import Request,urlopen
import numpy as np
from PIL import Image
import torch
from scipy.spatial.transform import Rotation
from robots.robotwin import mas_baseline as baseline
from robots.robotwin.env_server import RoboTwinEnvFacade,make_env
from robots.robotwin.env_client import RoboTwinEnvClient
from robots.robotwin.mas_supervisor import LocalTransport
from robots.robotwin.robot_spec import MODEL_SPEC,env_runtime_contract
from robots.robotwin.mas_plans import plans
from isolated_lingbot import IsolatedLingBot
from guide_conditioning import GuidedLingBot,Condition
from lingbot_geometry import LingBotGeometry
from objmem import ObjectMemory, Detection
from table_plane_localizer import point_on_world_plane
from guide_grounding import parse_grounding
from object_part_runtime import ground_views
from joint_contact_dev import capture
from target_stability_dev import TargetGate
from native_trust_dev import plan, admit, merge_prefix, merge_prefix_smoothed, prefix_compatible
from ray_consistency_dev import triangulate

W=Path(__file__).resolve().parent

def tcp(a,arm):
 p=np.asarray(a[:7] if arm=='left' else a[8:15]);q=p[3:7]
 return p[:3]+Rotation.from_quat(q[[1,2,3,0]]).apply([.12,0,0])

def initial_target(env,obs,instruction,url):
 img=Image.fromarray(obs['observation.images.cam_high']).convert('RGB').resize((320,240))
 b=io.BytesIO();img.save(b,format='JPEG',quality=85)
 req=Request(url.rstrip('/')+'/ground',data=json.dumps({'image':base64.b64encode(b.getvalue()).decode(),'instruction':instruction}).encode(),headers={'Content-Type':'application/json'},method='POST')
 with urlopen(req,timeout=120) as response:data=json.load(response)
 if data.get('coordinate_system')!='normalized_1000':raise ValueError('unexpected grounding coordinates')
 candidates=parse_grounding(data['text'],320,240,normalized=True);targets=[p for p in candidates if p['is_target']]
 detail={'model':data['model'],'proposals':candidates,'reason':None,'target_world':None}
 if len(targets)!=1:detail['reason']='ambiguous_or_missing_grounding';return None,detail
 camera=env.get_camera_meta('head');K=np.asarray(camera['intrinsic_K'],dtype=float).copy();K[0,:]*=320/camera['width'];K[1,:]*=240/camera['height']
 point=point_on_world_plane(targets[0]['point_xy'],K,np.asarray(camera['extrinsic_cv']),.78)
 # This is a surface point on an assumed table plane, not a validated object center.
 memory=ObjectMemory(lambda *_:[],confirm=1)
 snapshot=memory.update_detections(0,[Detection(label=targets[0]['label'],center=point.tolist(),extent=[0,0,0],embedding=[1.],confidence=.49)],{})
 obj=snapshot['objects'][0];target=np.asarray(obj['center'])+np.array([0,0,.10]);detail.update({'target_world':target.tolist(),'object_memory':snapshot,'reason':'exploratory_plane_point'})
 return target,detail

def main():
 p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--seed',required=True,type=int);p.add_argument('--mode',choices=('baseline','G2','G1+G2'),required=True);p.add_argument('--assets',required=True);p.add_argument('--model',required=True,type=Path);p.add_argument('--output',required=True,type=Path);p.add_argument('--ground-url');p.add_argument('--execution-chunk',type=int,default=50);p.add_argument('--smooth-prefix',action='store_true');p.add_argument('--split',choices=('dev','heldout'),default='dev');p.add_argument('--frozen-config',type=Path);args=p.parse_args()
 if not 1 <= args.execution_chunk <= MODEL_SPEC.use_length: raise ValueError('invalid execution chunk')
 if args.split == 'heldout' and (args.execution_chunk != MODEL_SPEC.use_length or args.smooth_prefix): raise ValueError('experimental execution options are DEV only')
 spec=json.loads((W/'guide_multitask_dev_plan.json').read_text())['tasks'];assert args.task in spec
 if args.split=='dev':
  assert args.seed in spec[args.task]['seeds']
  _,heldout=plans(str(Path(args.assets).parent));assert args.seed not in set().union(*map(set,heldout.values()))
 else:
  import subprocess
  if args.frozen_config is None:raise ValueError('committed freeze required')
  config_path=args.frozen_config.resolve();rel=str(config_path.relative_to(W));committed=subprocess.check_output(['git','show','HEAD:'+rel],cwd=W)
  if committed!=config_path.read_bytes():raise ValueError('uncommitted freeze')
  config=json.loads(committed)
  if config['task']!=args.task or args.seed not in config['heldout_seeds'] or args.mode not in ('baseline',config['selected_arm']):raise ValueError('outside heldout freeze')
  for source in config['locked_sources']:
   if subprocess.check_output(['git','show',config['code_commit']+':'+source],cwd=W)!=(W/source).read_bytes():raise ValueError('frozen source changed: '+source)
 if args.mode!='baseline' and (not args.ground_url or not args.ground_url.startswith(('http://127.0.0.1:','http://localhost:'))):raise ValueError('grounding endpoint must be local')
 # Avoid the ETH runner's deploy.py shadowing LingBot's installed deploy package.
 sys.path[:]=[p for p in sys.path if not p.endswith('/ETH_MAS_objmem_assoc')]
 from deploy.lingbot_vla_policy import LingbotVLAServer
 args.output.mkdir(parents=True,exist_ok=False);os.environ['ETH_EVALUATOR_RESULT']=str(args.output/'evaluator.json');os.environ['RPENT_ETH_ROBOT_APPROVAL']='1'
 policy=LingbotVLAServer(str(args.model),use_length=MODEL_SPEC.use_length,robot_norm_path=str(args.model/MODEL_SPEC.norm_stats),num_denoising_step=10,use_compile=False,robot_config=args.model/MODEL_SPEC.robot_config_relpath);sampler=IsolatedLingBot(policy);guide=GuidedLingBot(policy);baseline.seed_policy(args.seed)
 limit=spec[args.task]['limit'];meta=env_runtime_contract(task_name=args.task,task_config='demo_randomized',seed=args.seed,max_episode_steps=limit);env=RoboTwinEnvClient(LocalTransport(RoboTwinEnvFacade(make_env(args.task,'demo_randomized',args.seed,args.assets,limit),metadata=meta)),expected_meta=meta)
 info=env.last_info;instruction=env.last_reset_info['instruction'];target=None;target_detail={'reason':'baseline'} if args.mode=='baseline' else None;rows=[];conditioned_once=False;ground_attempts=0;gate=TargetGate()
 while not env.terminated and not env.truncated:
  step=int(info['episode_status']['take_action_cnt']);obs=baseline.policy_input(env,info,instruction);start=time.perf_counter();active=False
  # Public policy input only; exclusive files preserve every capture and action.
  capture=args.output/('step_%04d'%step);capture.mkdir(exist_ok=False)
  for key in ('cam_high','cam_left_wrist','cam_right_wrist'):
   Image.fromarray(np.asarray(obs['observation.images.'+key],dtype=np.uint8)).save(capture/(key+'.png'))
  np.save(capture/'proprio.npy',np.asarray(obs['observation.state']),allow_pickle=False)
  if not rows:
   fingerprints={}
   for key in ('cam_high','cam_left_wrist','cam_right_wrist'):
    arr=np.ascontiguousarray(obs['observation.images.'+key]); fingerprints[key]={'sha256':hashlib.sha256(arr.tobytes()).hexdigest(),'shape':list(arr.shape),'dtype':str(arr.dtype)}
   arr=np.ascontiguousarray(obs['observation.state']);fingerprints['proprio']={'sha256':hashlib.sha256(arr.tobytes()).hexdigest(),'shape':list(arr.shape),'dtype':str(arr.dtype)}
   (args.output/'reset_receipt.json').write_text(json.dumps({'task':args.task,'requested_seed':args.seed,'reset_info':env.last_reset_info,'policy_input':fingerprints},indent=2,default=str))
  from joint_contact_dev import capture as capture_metadata
  camera_metadata=capture_metadata(env,obs,capture)
  if args.mode!='baseline':
   ground_attempts+=1
   try:
    _plane,views=ground_views(env,obs,instruction,args.ground_url,capture,camera_metadata);raw,geometry=triangulate(views);target,decision=gate.check(raw,views);target_detail={'reason':geometry['reason'] if raw is None else decision['reason'],'geometry':geometry,'gate':decision,'views':views,'raw_target_world':raw.tolist() if raw is not None else None,'target_world':target.tolist() if target is not None else None}
   except Exception as exc:target=None;target_detail={'reason':'grounding_or_projection_error','error':type(exc).__name__+': '+str(exc),'target_world':None}
  seed=args.seed*10000+step*10
  reference=None
  if target is not None:
   reference=np.asarray(sampler.infer(obs,seed)['action'])
   acts=reference
   try:
    waypoint,screen=plan(reference[:MODEL_SPEC.use_length],obs['observation.state'],target)
    target_detail['native_approach_screen']=screen
    if waypoint is None:
     target_detail['reason']=screen['reason']
    else:
     arm=screen['arm'];prefix=screen['prefix_length'];geo=LingBotGeometry(policy.vla.feature_transform,arm,horizon=prefix)
     pose=reference[:,:7] if arm=='left' else reference[:,8:15]
     x=torch.zeros((1,policy.vla.model.config.n_action_steps,policy.vla.model.config.max_action_dim));x[0,:,geo.offset:geo.offset+7]=torch.as_tensor((pose-np.asarray(geo.bias))/np.asarray(geo.scale))
     mask,values=geo.waypoint(x.shape,waypoint,x)
     cond=Condition(target=waypoint,path=geo.path,mask=mask,values=values)
     proposed=np.asarray(guide.infer(obs,seed,cond=cond,mode=args.mode,strength=100.)['action'])[:MODEL_SPEC.use_length]
     np.save(capture/'proposed_guided_action.npy',proposed,allow_pickle=False)
     proposed=(merge_prefix_smoothed if args.smooth_prefix else merge_prefix)(reference[:MODEL_SPEC.use_length],proposed,arm,prefix)
     accepted,admission=admit(reference[:MODEL_SPEC.use_length],proposed)
     compatible=prefix_compatible(reference[:MODEL_SPEC.use_length],proposed,arm,prefix)
     offset=0 if arm=='left' else 8
     prefix_dose=float(np.max(np.linalg.norm(proposed[:prefix,offset:offset+3]-reference[:prefix,offset:offset+3],axis=1)))
     admission['prefix_exact_compatibility']=compatible;admission['prefix_max_xyz_delta_m']=prefix_dose;admission['prefix_smoothing']=args.smooth_prefix
     if not compatible:admission['reason']='prefix_compatibility_failed'
     elif prefix_dose <= 1e-6:admission['reason']='zero_prefix_dose'
     accepted=accepted and compatible and prefix_dose > 1e-6
     target_detail['sampler_waypoint_world']=waypoint.tolist();target_detail['admission']=admission
     if accepted:acts=proposed;active=True;conditioned_once=True
     else:target_detail['reason']=admission['reason']
   except Exception as exc:
    target_detail['reason']='guidance_screen_or_sampler_error';target_detail['screen_error']=type(exc).__name__+': '+str(exc)
  else:acts=np.asarray(sampler.infer(obs,seed)['action'])
  acts=acts[:MODEL_SPEC.use_length]
  np.save(capture/'sampled_action.npy',acts,allow_pickle=False)
  if reference is not None:
   reference=reference[:MODEL_SPEC.use_length]
   np.save(capture/'native_reference.npy',reference,allow_pickle=False)
  if acts.ndim!=2 or acts.shape[1]!=16 or not np.isfinite(acts).all():raise ValueError('invalid action chunk')
  dose=None
  if reference is not None and reference.shape==acts.shape:
   delta=acts[:,[0,1,2,8,9,10]]-reference[:,[0,1,2,8,9,10]]
   dose={'max_arm_xyz_m':float(max(np.linalg.norm(delta[:,:3],axis=1).max(),np.linalg.norm(delta[:,3:],axis=1).max())),'rms_xyz_m':float(np.sqrt(np.mean(delta**2))),'scope':'same-observation same-seed native sample, before execution'}
  xyz=acts[:,[0,1,2,8,9,10]];duration=time.perf_counter()-start
  env.chunk_step(acts[:args.execution_chunk],action_type='ee');info=env.last_info
  executed=int(info['executed_actions'])
  if reference is not None and reference.shape==acts.shape and executed>0:
   dd=acts[:executed,[0,1,2,8,9,10]]-reference[:executed,[0,1,2,8,9,10]]
   dose['executed_prefix_max_arm_xyz_m']=float(max(np.linalg.norm(dd[:,:3],axis=1).max(),np.linalg.norm(dd[:,3:],axis=1).max()))
  row={'step':step,'condition_applied':active,'fallback_reason':None if active or args.mode=='baseline' else target_detail.get('reason'),'target_detail':target_detail if args.mode!='baseline' else None,'sampling_seconds':duration,'action_dose':dose,'executed':int(info['executed_actions']),'ee_second_difference_rms_m':float(np.sqrt(np.mean(np.diff(xyz,n=2,axis=0)**2))),'ee_path_span_m':float(np.max(np.linalg.norm(xyz-xyz[0],axis=1)))};rows.append(row)
  with (args.output/'chunks.jsonl').open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
 # Video is a sparse chunk-boundary public-observation record, not a full-frame rollout.
 import cv2
 frames=sorted(args.output.glob('step_*/cam_high.png'))
 if frames:
  first=cv2.imread(str(frames[0])); writer=cv2.VideoWriter(str(args.output/'chunk_observations.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),2,(first.shape[1],first.shape[0]))
  if writer.isOpened():
   for frame in frames: writer.write(cv2.imread(str(frame)))
   writer.release()
 env.end_episode();result=json.loads((args.output/'evaluator.json').read_text())
 with (args.output/'result.json').open('x') as f:json.dump({'task':args.task,'seed':args.seed,'arm':args.mode,'episode_status':result,'target':target_detail,'chunks':len(rows),'conditioned_chunks':sum(r['condition_applied'] for r in rows),'ground_attempts':ground_attempts,'median_sampling_seconds':float(np.median([r['sampling_seconds'] for r in rows])),'scope':args.split+', public-observation target gate, native approach screen, bounded sampler waypoint and candidate admission; exploratory DEV'},f,indent=2);f.flush();os.fsync(f.fileno())
 sys.stdout.flush();sys.stderr.flush();os._exit(0)
if __name__=='__main__':main()
