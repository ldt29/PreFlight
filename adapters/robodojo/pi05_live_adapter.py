"""Research-only RoboDojo Pi05 candidate-aware image guidance adapter.

No simulator object state or reward is used. It is intended only for isolated
simulation experiments; limits are exploratory, not real-robot safety limits.
"""
import copy,hashlib,io,json,os,time,types,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
import jax,jax.numpy as jnp
from openpi.models import model as model_lib
from openpi.shared import nnx_utils
from XPolicyLab.policy.Pi_05.model import Model as BaseModel,slice_stacked_obs
from XPolicyLab.utils.process_data import unpack_robot_state
from terra_localiser.tools import ObservationTools
from cf_vendor.cf_v1 import backend
from pi05_action_decode import load_action_quantiles,decode_actions
from pi05_native_output import decode_policy_actions
from pi05_x5_fk import load_chain,link6_in_base
from pi05_compare_fk import pose_matrix
from pi05_spatial_cost import endpoint_path,endpoint_cost
from pi05_depth_geometry import depth_target
from pi05_jaw_center import load_jaw_center,jaw_endpoint_cost,jaw_path
from pi05_image_cost import project_path,image_endpoint_cost
from pi05_guided_sampler import sample_actions_guided
from pi05_action_guard import select_action
from pi05_visual_feedback import compose as compose_feedback_panel, snapshot_wrists
from pi05_backtrack import backtrack
from pi05_phase_evidence import GraspEvidenceGate
from pi05_target_point_evidence import draw_target_crosshair, target_point_supported, mark_crop_point
from pi05_crop_correction import choose_correction
from pi05_target_reobserve import TargetReobserveGate
from pi05_identity_recheck import marked, check_identity
from pi05_task_roles import validate_roles,select_target
from pi05_candidate_depth_audit import audit_candidates
from pi05_candidate_association import propose_alternative
from pi05_candidate_context import mark_alternatives
from pi05_action_memory import summarize_command,compare_observation_to_command
from pi05_initial_observation import save_first_rgb,save_first_policy_fingerprint

AGP_GUIDANCE_RADIUS_M = .005  # DEV calibration; execution guards remain unchanged.

PROMPT='''You supervise a simulated robot on the specified task. The left panel
is the current head RGB: when candidate information is provided, yellow and cyan lines project the unexecuted left and
right AGP TCP grasp-center candidate motion and circles show their endpoints; a red box marks a Qwen
2D target hypothesis. The black-outlined white broken crosshair marks the exact sampled target point; its center is left unobscured. The middle panel is an unmarked enlarged crop of that region.
If scene_roles is present, the agent selected source and destination from the initial numbered candidates; they are hypotheses and their positions can become stale. If focus_binding is present, the crosshair indicates the same-object candidate proposed by proximity and checked against an earlier marked observation; detector is_target labels remain unchanged and may refer to a different object. This association can be wrong. Magenta rings and numbers in the current head panel mark other detector hypotheses; their numbers index ground.result.candidates. These are unverified, may be same-class objects, and are not confirmed task roles or identities. Compare them with the candidate and observed history before suggesting a correction. The host rechecks any correction.
The right panel shows the unmarked observation immediately before the previous
executed chunk, if available. Compare it with the current observation to describe
visible changes; perspective and occlusion may be misleading, so do not infer
object movement, a grasp, or causality without clear evidence.
Use the task and current observation, and use candidate and execution feedback only when provided. Previous command targets are what was issued, not proof of execution; compare them with observed joint feedback and images, and report uncertainty. Object
identity and the point are hypotheses; the TCP grasp center is not the fingertip; depth, contact,
collision and task success are unknown. Bottom panels show current left/right wrist views and, when available, the previous head crop at the same image region. When present, the labeled previous left/right wrist views are in the lower original panel; compare with the labeled current wrists. An additional bottom row labeled past observation chunk contains earlier head-camera images, not wrist views. Camera or object movement and occlusion can change correspondences; these views are not calibrated target projections. Return only JSON with keys:
target_visible (boolean), target_point_on_target (boolean), corrected_target_crop_xy (two numbers or null), corrected_target_head_xy (two numbers or null), intervene (boolean), arm (left/right/none), strength
(0/1/5), phase (exactly approach/grasp/place/unknown), reason (string), uncertainty (string), expected_effect
(string), recheck (string), veto_category (candidate_on_target/target_not_visible/identity_contradiction or null), veto_evidence (an object with source and evidence, or null). The evidence source must name current_head, current_wrist, observation_history, or candidate_preview, and evidence must state the concrete visible comparison or contradiction. Cite only an actually provided view/history/candidate; observation-only inputs do not support candidate-preview vetoes. Candidate-on-target requires a visible target and the exact crosshair on it. Target-not-visible requires target_visible false. A bare uncertain, not sure, or looks fine is not observable veto evidence. When intervening set both veto fields null. If no supported metric action can be specified because required evidence is missing, set both veto fields null and state what is missing; the host records an evidence/format rejection, not a valid agent veto. Choose none and strength 0 when not intervening. Only
propose guidance by default in observable approach, pre-contact or pre-grasp, and pre-place after confirmed grasp. Encode a visibly pre-contact or pre-grasp approach as phase approach, an observable grasp attempt as phase grasp, and a pre-place/placing motion after confirmed grasp as phase place. Use unknown if the phase cannot be established from observations and explain the missing evidence. Use only those four exact phase tokens; do not return descriptive variants such as pre-grasp or pre-grasp approach. Never label a held-object motion approach merely to obtain admission. Select how to guide from the visible target and, when provided, use the candidate endpoint as an adjustable prior rather than proof. Veto only with a stated observable reason: concrete evidence that the candidate endpoint is already on the target, the target is not visible, or its identity is contradicted. A bare claim of uncertainty or that the candidate looks fine is not a veto. State the target source and visual evidence in reason. The host will independently validate any proposal. These previews are approximate and cannot establish collision clearance, contact, identity or success. Set target_point_on_target true only if the exact crosshair center is visibly on the requested task target object; false if it lies on the gripper, background, is occluded, or is uncertain. The red box alone does not validate the point. If the crosshair is off target but the requested target is visible in the middle 320x320 crop, suggest corrected_target_crop_xy as [x,y] in that crop; otherwise use null. If the target is visible outside the crop, propose corrected_target_head_xy as [x,y] in the left current head panel, using its original image pixel coordinates; otherwise null. The host must recheck the proposed point before using it.
Also return grasp_visual as an object with boolean fields key_visible, gripper_visible,
key_moves_with_gripper, key_above_surface, drop_suspected, and visual_evidence
as a short string describing visible evidence. The legacy fields key_visible, key_moves_with_gripper and key_above_surface describe the task source object specified in the request, whatever its name; they do not require a literal key. Set booleans false if uncertain.
Do not infer motion from one frame or a closed-gripper command. If the selected
target is keyhole, recommend guidance only if the key is still visibly held.
For each intervention return position_tolerance_m (a number from .003 to .02 meters) and region_evidence (a brief visual/geometric reason). This is an uncertain tolerance around your proposed short-term TCP goal, not the object surface or measured grasp affordance. Use null tolerance and abstain if no supported region can be specified. The sampler preserves the candidate gripper commands and encourages its wrist orientation and trajectory. The host validates the executed prefix, region and rotation; never claim this ensures contact. For each intervention, also return tcp_delta_base_m: exactly three finite numbers in meters describing one short Cartesian translation of the chosen arm grasp-center TCP, in that arm base frame, relative to its current TCP. The vector norm must be between .001 and .06 meters. Use the action_geometry in the request and the candidate preview to choose a cautious immediate approach, adjustment, or lift; only propose when supported by the current observation. Do not move or close the gripper yourself. If no supported region or frame-valid translation can be specified, return null and state the observable missing evidence; the host will reobserve rather than bypass its checks. The agp_wrist_gap gives estimated finger pad separation from each current wrist RGB image and the public robot model, in millimeters. It is not a grasp or object identity measurement: a large gap can be open fingers, an obstructed object, or error. A low or unavailable quality result cannot confirm anything. Compare with wrist views and observed motion; do not infer a grasp from gap alone. The redetected_geometry_hypothesis compares independently detected points that can lie on different objects or surfaces. It does not prove motion, progress, identity, contact or grasp; use only as an uncertain visual cross-check. The source_track_hint, if present, is image-space optical flow around an unverified prior visual hypothesis; it can drift or follow background, and does not establish object identity, grasp, motion in 3D, contact, or safety. Compare it with observations and other evidence rather than trusting it as a target. The observed_relative_motion summary is derived from an unverified tracked image point, simulated depth, and jaw-joint midpoint proxy; camera occlusion or background tracking may make it wrong. It is only a hypothesis, never proof of identity, contact or grasp. Compare with images and remain uncertain when evidence conflicts. Do not assert a grasp or task completion from a gripper command. Request: '''

class MemGuideModel(BaseModel):
 def __init__(self,model_cfg):
  super().__init__(model_cfg)
  self.mode=os.environ['MG_MODE'];self.out=Path(os.environ['MG_RUNTIME_OUT']);self.out.mkdir(exist_ok=False,parents=True)
  self.chunk=0;self.raw=None;self.previous=None;self.feedback=None;self.feedback_updates=0;self.previous_head=None;self.previous_wrists={};self.grasp_gate=GraspEvidenceGate();self.target_gate=TargetReobserveGate();self.identity_reference=None;self.identity_role=None
  self.last_indexed_nomination_chunk=None
  self.source_track_point=None;self.source_track_role=None;self.observed_motion_previous=None;self.redetect_geometry_previous=None;self.focus_reference=None;self.focus_wrists={};self.focus_point=None;self.focus_role=None;self.scene_plan=None;self.focus_recovery=__import__("pi05_focus_recovery").FocusRecovery()
  from pi05_attempt_history import AttemptHistory
  self.attempt_history=AttemptHistory()
  from pi05_visual_history import VisualHistory
  self.visual_history=VisualHistory()
  self.horizon=int(os.environ.get('MG_HORIZON','16'));self.seed=int(os.environ.get('MG_SEED','4207'))
  if self.mode not in ('baseline','observation_guidance','candidate_no_feedback','agent') or not 1<=self.horizon<=50:raise ValueError('invalid runtime mode')
  self.chain=load_chain(os.environ['MG_URDF']);import yaml; self.jaw_offset=np.array([float(yaml.safe_load((Path(os.environ['MG_URDF']).parent / "robot_config.yml").read_text())["gripper_bias"]),0.,0.]);self.lo,self.hi=load_action_quantiles(Path(model_cfg['ckpt_name'])/'assets/arx_x5_sim/norm_stats.json')
  tree=ET.parse(os.environ['MG_URDF']).getroot();self.limits=np.array([[float(tree.find("joint[@name='joint%d']/limit"%i).get(x)) for x in ('lower','upper')] for i in range(1,7)])
  if os.environ.get('MG_REVIEW_BACKEND','codex')=='openai_api':
   from pi05_api_backend import ApiBackend
   self.agent=ApiBackend(timeout=120)
  elif os.environ.get('MG_REVIEW_BACKEND','codex')=='openai_api_fallback':
   from pi05_api_backend import ApiBackend
   from pi05_model_fallback import FallbackBackend
   self.agent=FallbackBackend(ApiBackend(timeout=120),backend.TerraBackend(binary=os.environ['MG_CODEX'],timeout=120))
  elif os.environ.get('MG_REVIEW_BACKEND','codex')=='codex':
   self.agent=backend.TerraBackend(binary=os.environ['MG_CODEX'],timeout=120)
   if os.environ.get('MG_AGENT_V14','0')=='1':
    from pi05_v14_backend import DirectCLI
    self.agent=DirectCLI(self.agent)
  else:raise ValueError('unknown review backend')
  from pi05_review_telemetry import ReviewTelemetry
  self.agent=ReviewTelemetry(self.agent,self._log,capture_dir=self.out/'review_inputs',prompt_provider=lambda:backend.PROMPT)
  self.rgbd_enabled=os.environ.get('MG_AGENT_RGBD','0')=='1'
  self.approach_only=os.environ.get('MG_APPROACH_ONLY','0')=='1'
  self.execution_enabled=os.environ.get('MG_EXECUTION_STANDOFF','0')=='1'
  self.point_enabled=os.environ.get('MG_G1_POINT','0')=='1'
  self.v14_enabled=os.environ.get('MG_AGENT_V14','0')=='1'
  if self.v14_enabled and not self.point_enabled:raise ValueError('v1.4 requires qualified G1 tool profile')
  if self.v14_enabled and os.environ.get('MG_REVIEW_BACKEND','codex')!='codex':raise ValueError('registered v1.4 uses one bounded Codex route, no fallback/retry')
  if self.point_enabled:
   if not (self.rgbd_enabled and self.approach_only and self.execution_enabled):
    raise ValueError('G1 point tool requires RGB-D, approach-only and execution guard')
   from pi05_point_tool import calibration
   self.point_strength=calibration(os.environ['MG_POINT_CALIBRATION_PATH'],os.environ['MG_POINT_CALIBRATION_SHA256'],v14=self.v14_enabled)
  self._execution_prefix=None;self._observation_serial=0
  self.execution_stand_off_m=float(os.environ.get('MG_STAND_OFF_M','.02'))
  self.execution_tracking_margin_m=float(os.environ.get('MG_TRACKING_MARGIN_M','.007'))
  if self.execution_enabled and not (self.rgbd_enabled and self.approach_only):
   raise ValueError('execution guard requires registered RGB-D approach-only profile')
  if self.execution_enabled and (not np.isfinite(self.execution_stand_off_m) or self.execution_stand_off_m<=0 or not np.isfinite(self.execution_tracking_margin_m) or self.execution_tracking_margin_m<0):
   raise ValueError('invalid registered execution range limits')
  if any(os.environ.get(name,'0') not in ('0','1') for name in ('MG_AGENT_RGBD','MG_APPROACH_ONLY','MG_EXECUTION_STANDOFF')):
   raise ValueError('invalid RGB-D/approach profile flag')
  self.rgbd_packet=None
  if self.rgbd_enabled:
   from pi05_rgbd_review import RgbdReview
   self.rgbd_archive=self.out/'sensor_packets';self.rgbd_archive.mkdir(exist_ok=False)
   self.agent=RgbdReview(self.agent,backend,lambda:self._current_rgbd(),candidate_blind=self.mode=='observation_guidance')
  if self.v14_enabled:
   from pi05_v14_budget import Budget,PacedReview,ApproachLatch
   from pi05_v14_runtime import gate
   self.v14_gate_sha=os.environ['MG_COMPARISON_GATE_SHA256']
   self.comparison_enabled=gate(os.environ['MG_COMPARISON_GATE_PATH'],self.v14_gate_sha)
   import json as _v14_json
   if _v14_json.loads(Path(os.environ['MG_POINT_CALIBRATION_PATH']).read_text()).get('cost_mode')!='absolute':raise ValueError('absolute calibration must match absolute cost')
   if self.comparison_enabled:
    from pi05_point_tool import calibration
    self.comparison_strength=calibration(os.environ['MG_COMPARISON_CALIBRATION_PATH'],os.environ['MG_COMPARISON_CALIBRATION_SHA256'],v14=True)
    if _v14_json.loads(Path(os.environ['MG_COMPARISON_CALIBRATION_PATH']).read_text()).get('cost_mode')!='comparison':raise ValueError('comparison calibration must match path cost')
   self.v14_budget=Budget(self._log,verification_seconds=5.,verification_uses_model=False);self.v14_latch=ApproachLatch()
   self.agent=PacedReview(self.agent,self.v14_budget)
  self.samplers={} 
  self.dynamic_roles=os.environ.get('MG_DYNAMIC_ROLES','0')=='1';self.roles_ready=not self.dynamic_roles
  self.object_role,self.destination_role=validate_roles('source object','destination object') if self.dynamic_roles else validate_roles(os.environ.get('MG_OBJECT_ROLE','key'),os.environ.get('MG_DESTINATION_ROLE','keyhole'))
  self.multi_object_mode=os.environ.get("MG_MULTI_OBJECT","0")
  if self.multi_object_mode not in ("0","1"):raise ValueError("invalid multi object mode")
  if self.dynamic_roles and self.multi_object_mode!='0':raise ValueError('dynamic roles infer multi-object behavior from task evidence')
  self.multi_object=None
  if self.multi_object_mode=="1":
   from pi05_multiobject_memory import MultiObjectMemory
   self.multi_object=MultiObjectMemory()
  self.generic_source_role=self.object_role
  if self.dynamic_roles:
   backend.PROMPT=(PROMPT.replace('requested task target object','source or destination role named in the request')
                   .replace('target is keyhole, recommend guidance only if the key is still visibly held.','target is the destination, recommend guidance only if the source object is still visibly held.')
                   .replace('Also return grasp_visual as an object','The grasp_visual key_* field names refer to the source role in the request. Also return grasp_visual as an object'))
  else:
   backend.PROMPT=(PROMPT.replace('requested task target object',f'requested {self.object_role} or {self.destination_role}')
                   .replace('target is keyhole, recommend guidance only if the key is still visibly held.',f'target is {self.destination_role}, recommend guidance only if the {self.object_role} is still visibly held.')
                   .replace('Also return grasp_visual as an object',f'The grasp_visual key_* field names refer to the {self.object_role}. Also return grasp_visual as an object'))
  if self.multi_object_mode=="1" or self.dynamic_roles:
   backend.PROMPT += (" Also return placement_visual as an object with exactly these keys: identity_consistent, visibly_held, inside_destination, gripper_separated, stationary. Each must be true, false, or null. These are uncertain current visual judgments about the active source object, not the destination; set null when uncertain. Do not infer from gripper commands. A target inside the destination does not by itself verify orientation or task success. ")
  if self.approach_only:
   backend.PROMPT += (' This registered profile permits guidance ONLY in observable approach. Grasp, contact, transport and place use the frozen VLA; earlier broader phase wording does not authorize them. Unknown is not approach. ')
  if self.point_enabled:
   backend.PROMPT=backend.PROMPT.replace('Candidate-on-target requires a visible target and the exact crosshair on it.','Candidate-on-target requires a concrete comparison showing the unexecuted native candidate endpoint is already suitably aligned with the intended visible part. The target crosshair marks the proposed goal, not the candidate endpoint: a crosshair on the object alone does not support this veto.')
   begin=backend.PROMPT.index('For each intervention return position_tolerance_m')
   end=backend.PROMPT.index('The agp_wrist_gap',begin)
   backend.PROMPT=backend.PROMPT[:begin]+('For each intervention, identify the source object and its visible pregrasp approach part in reason. Confirm or correct the marked keypoint on that part, choose the arm and observable phase. The host lifts the checked keypoint with native depth and constructs a bounded approach condition; G1 squared point cost inside frozen sampling executes it. Do not author a Cartesian translation, waypoint trajectory, grasp command or reward. Return null for legacy tcp_delta_base_m, position_tolerance_m and region_evidence. The host uses one calibrated fixed strength when approved; strength 1 is a proposal marker, not a choice of sampler coefficient. Native VLA handles grasp, transport and place. ')+backend.PROMPT[end:]
   backend.PROMPT += (' Also return target_part: a nonempty name of the visibly supported source approach part when intervening, otherwise null. In this point-tool profile, target_point_on_target validates the exact crosshair on that named part, not merely anywhere on the object. If the part is unsupported, explain the missing evidence; never invent a part to pass admission. ')
   backend.PROMPT += (' Distinguish source approach before an attempt from post-attempt withdrawal and reset/home motion using the current and past observations and, when provided, the candidate. A visible ungrasped object and open fingers alone do not establish approach. When the observations show retreat after an attempt, state that evidence and use phase unknown for native handoff; do not relabel withdrawal as approach merely because the object remains on the table. Unknown phase is a host handoff, not a claim that the target is invisible or an unsupported veto. ')
  if self.v14_enabled:
   backend.PROMPT += (' When intervention_ledger is provided, its consumed-action receipts and episode-local trust counts support only their stated public TCP-geometry relation. Unconsumed/rejected proposals earn no positive support; these counts never prove object motion, grasp or success. v1.4: comparison-first when qualified; otherwise the registered point fallback. Strength is host-calibrated with late-step adaptive attenuation. Guidance requires two observable approach observations, measured range hysteresis, and a separate all-view G versus C0 verification. No verification approval means native C0. ')
  self._log({'event':'init','mode':self.mode,'horizon':self.horizon,'seed':self.seed,'review_backend':os.environ.get('MG_REVIEW_BACKEND','codex'),
             'rgbd_profile':self.rgbd_enabled,'approach_only':self.approach_only,'execution_profile':self.execution_enabled,
             'v14_profile':self.v14_enabled,'v14_verifier':'VERITAS_style_public_RGBD_geometry_001' if self.v14_enabled else None,'comparison_enabled':getattr(self,'comparison_enabled',None),'point_g1_profile':self.point_enabled,'fixed_point_strength':self.point_strength if self.point_enabled else None,
             'point_calibration_sha256':os.environ.get('MG_POINT_CALIBRATION_SHA256') if self.point_enabled else None,
             'stand_off_m':self.execution_stand_off_m if self.execution_enabled else None,
             'tracking_margin_m':self.execution_tracking_margin_m if self.execution_enabled else None,
             'scope':'simulation research, no task object ground truth'})
  from pi05_episode_ledger import EpisodeLedger
  import re
  version=os.environ.get('MG_RUNTIME_ACTOR_COMMIT','')
  if not re.fullmatch('[0-9a-f]{40}',version):raise ValueError('registered runtime actor identity required')
  norm_path=Path(model_cfg['ckpt_name'])/'assets/arx_x5_sim/norm_stats.json'
  self._contract_failed_calls=[]
  self.ledger=EpisodeLedger(self.out,version=version,episode_id=os.environ['ROBODOJO_RUN_ID'],emit=self._log,
    policy_metadata={'checkpoint':str(model_cfg['ckpt_name']),'normalization_path':str(norm_path),'normalization_sha256':hashlib.sha256(norm_path.read_bytes()).hexdigest(),'candidate_seed_base':self.seed,'horizon':self.horizon})
  self._log({'event':'contract_init','version':version,'scope':'public observation and suggestion ledger; v1.4 supplies scoped consumed-action geometry evidence to full-agent only' if self.v14_enabled else 'public observation and suggestion ledger; geometry evidence counts logged but NOT supplied to the model in this version'})
 def _log(self,row):
  if row.get('event')=='review_call':
   row=dict(row,chunk=self.chunk)
   if row.get('status') not in ('ok','success') and hasattr(self,'_contract_failed_calls'):
    self._contract_failed_calls.append(copy.deepcopy(row))
  with (self.out/'events.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
 def _contract_capture(self,raw,cal,state):
  self._contract_failed_calls=[]
  try:
   tcps={}
   for arm,start in (('left',0),('right',7)):
    root=np.asarray(pose_matrix(cal[arm+'_root_world_wxyz']),float)
    tcp=root@np.asarray(link6_in_base(jnp.asarray(state[start:start+6]),self.chain))@np.r_[self.jaw_offset,1.]
    tcps[arm]=tcp[:3]
   self.ledger.capture(self.chunk,rgb=raw['vision']['cam_head']['color'],state=state,calibration=cal,tcp_world_m=tcps)
   self._trace_public_robot(raw,chunk=self.chunk,kind='action_selection',nominal=tcps)
  except Exception as exc:
   self._log({'event':'contract_error','chunk':self.chunk,'stage':'public_capture','error_type':type(exc).__name__,'scope':'record unavailable; native action/admission unchanged'})
 def _current_rgbd(self):
  if self.rgbd_packet is None:raise ValueError('required RGB-D observation unavailable')
  return self.rgbd_packet
 def _prepare_rgbd(self,raw,cal,candidate,physical):
  from pi05_rgbd_packet import collect,array_ref
  frames,refs=collect(raw['vision'],cal['views'],observation_ref=os.environ['ROBODOJO_RUN_ID']+':chunk:'+str(self.chunk))
  world_paths=self._native_tcp_paths(physical[:self.horizon],cal)
  if not np.isfinite(world_paths).all():raise ValueError('nonfinite native candidate TCP path')
  archive=self.rgbd_archive/('frame_%04d.npz'%self.chunk)
  arrays={name+'__'+key:value for name,frame in frames.items() for key,value in frame.items()}
  with archive.open('xb') as stream:np.savez_compressed(stream,**arrays)
  refs.update(archive_file=archive.name,archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
  if getattr(self,'v14_enabled',False):
   from pi05_v14_sensor_validity import validate
   try:validate(frames)
   except ValueError as exc:
    self._log({'event':'rgbd_sensor_invalid','chunk':self.chunk,'archive_path':str(archive),'archive_sha256':refs['archive_sha256'],'error':str(exc)})
    raise
  candidate_ref={'normalized':array_ref(candidate),'native_physical':array_ref(physical),'horizon':self.horizon,
                 'world_path':array_ref(world_paths),
                 'tcp_offset_link6_m':self.jaw_offset.tolist(),
                 'path_scope':'public URDF/FK TCP approximation from native physical candidate, no executed motion'}
  self.rgbd_packet=(frames,refs,world_paths,candidate_ref)
  self._log({'event':'rgbd_sensor_packet','chunk':self.chunk,'metadata':refs,
             'archive_path':str(archive),'candidate_overlay_reference':candidate_ref,'candidate_world_path_m':world_paths.tolist()})
 def _native_tcp_paths(self,physical,cal):
  paths=[]
  for arm,start in (('left',0),('right',7)):
   root=np.asarray(pose_matrix(cal[arm+'_root_world_wxyz']),float)
   transforms=np.asarray(jax.vmap(lambda q:link6_in_base(q,self.chain))(jnp.asarray(physical[:,start:start+6])))
   paths.append(((root@transforms)@np.r_[self.jaw_offset,1.])[:,:3])
  return np.stack(paths,axis=1)
 def _execution_frame(self,cal):
  keys=('left_root_world_wxyz','right_root_world_wxyz','env_origin_world_m')
  values={k:np.asarray(cal[k],float).tolist() for k in keys}
  return 'RoboDojo-fixed-world:'+hashlib.sha256(json.dumps(values,sort_keys=True,allow_nan=False).encode()).hexdigest()
 def _execution_public(self):
  raw=self.raw;cal=raw['memguide_calibration']
  public={'counter':int(raw['memguide_dispatch_counter']),
          'observation_ref':os.environ['ROBODOJO_RUN_ID']+':obs:'+str(self._observation_serial),
          'candidate_ref':self._execution_candidate_ref,'phase':self._execution_phase,
          'phase_source_ref':self._execution_source_ref,'grasp_confirmed':bool(self.grasp_gate.confirmed)}
  try:
   from pi05_public_robot_trace import sdk_trace
   trace=sdk_trace(raw,self.jaw_offset)
   public['tcp_world_m']=np.array([trace['arms'][a]['sdk_tcp_world_m'] for a in ('left','right')])
   q=np.asarray(slice_stacked_obs(self.observation_window,0)['state'])
   public['gripper']=q[[6,13]];public['frame_ref']=self._execution_frame(cal)
   self._log({'event':'execution_public_robot','chunk':self._execution_prefix.chunk,
              'observation_ref':public['observation_ref'],'counter':public['counter'],
              'frame_ref':public['frame_ref'],'sdk_trace':trace,'gripper':public['gripper'].tolist(),
              'phase_source_ref':public['phase_source_ref'],'source_phase':public['phase']})
  except (ValueError,KeyError,TypeError):
   public.update(tcp_world_m=None,gripper=None,frame_ref='public_robot_frame_unavailable')
  return public
 def _begin_execution(self,report,candidate,selected,state):
  from pi05_execution_binding import BoundPrefix
  from pi05_execution_standoff import digest
  self._execution_candidate_ref=digest(candidate)
  self._execution_phase=((report.get('decision') or {}).get('output') or {}).get('phase','unknown')
  self._execution_source_ref=os.environ['ROBODOJO_RUN_ID']+':obs:'+str(self._observation_serial)
  cal=self.raw['memguide_calibration'];guard=None;forced=None
  if report.get('admission') in ('accepted','agp_service_execution_accepted'):
   try:
    x,y=np.rint(report['execution_surface_pixel_xy']).astype(int)
    depth=np.asarray(self.raw['vision']['cam_head']['depth']);k=np.asarray(cal['intrinsic'],float)
    yy,xx=np.mgrid[y-1:y+2,x-1:x+2];z=depth[y-1:y+2,x-1:x+2]
    if z.shape!=(3,3) or not np.isfinite(z).all() or np.any(z<=0) or np.ptp(z)>.03:raise ValueError('public surface patch unavailable')
    points=np.stack(((xx-k[0,2])*z/k[0,0],(yy-k[1,2])*z/k[1,1],z),axis=-1).reshape(-1,3)
    t=np.asarray(cal['camera_to_world'],float)@np.diag([1.,-1.,-1.,1.])
    cloud=points@t[:3,:3].T+t[:3,3]
    guard={'candidate_tcp_world':self._native_tcp_paths(candidate,cal),
           'selected_tcp_world':self._native_tcp_paths(selected,cal),'surface_cloud_world':cloud,
           'arm':report['decision']['output']['arm'],'source_ref':self._execution_source_ref,
           'candidate_ref':self._execution_candidate_ref,'frame_ref':self._execution_frame(cal),
           'stand_off_m':self.execution_stand_off_m,'tracking_margin_m':self.execution_tracking_margin_m}
   except (ValueError,KeyError,TypeError,np.linalg.LinAlgError) as exc:forced='execution_range_unavailable:'+str(exc)
  pack=lambda a:unpack_robot_state(a,self.action_type,self.robot_action_dim_info,source_type='obs')
  self._execution_start_state=np.asarray(state).copy()
  self._execution_prefix=BoundPrefix(chunk=report['chunk'],candidate=candidate,sampled=selected,
       pack=pack,emit=self._log,output=self.out,public=self._execution_public,guard_kwargs=guard,forced_native_reason=forced)
 def execution_select(self,request):
  if not self.execution_enabled or self._execution_prefix is None:raise ValueError('execution profile unavailable')
  return self._execution_prefix.select(request)
 def execution_ack(self,request):
  if not self.execution_enabled or self._execution_prefix is None:raise ValueError('execution profile unavailable')
  return self._execution_prefix.acknowledge(request)
 def _finish_execution(self,reason):
  if self._execution_prefix is None:return None
  prefix=self._execution_prefix;record=prefix.seal(reason)
  self.ledger.attest_consumption(record)
  if self.previous is not None and record['consumed']:
   self.previous['sampled_command']=self.previous['command']
   self.previous['command']=summarize_command(prefix.candidate[:record['consumed']],np.stack(prefix.effective),self._execution_start_state)
   self.previous['execution_consumption']={k:record[k] for k in ('consumed','changed_consumed','archive_sha256')}
  self._execution_prefix=None
  return record
 def execution_close(self):
  if not self.execution_enabled:raise ValueError('execution profile unavailable')
  return self._finish_execution('native_episode_returned')
 def _trace_public_robot(self,raw,*,chunk,kind,observed_update=None,nominal=None):
  # This record is deliberately absent from self.feedback and reviewer inputs.
  # No admission, target, trust or action value depends on the diagnostic.
  if os.environ.get('MG_PUBLIC_ROBOT_TRACE','0')!='1':return
  try:
   from pi05_public_robot_trace import sdk_trace
   trace=sdk_trace(raw,self.jaw_offset)
   event={'event':'public_robot_kinematics','chunk':chunk,'observation_kind':kind,
          'observed_update_in_prefix':observed_update,'trace':trace}
   if nominal is not None:
    event['nominal_urdf_tcp_world_m']={a:np.asarray(nominal[a],float).tolist() for a in ('left','right')}
    event['sdk_vs_urdf_tcp_error_m']={a:float(np.linalg.norm(np.asarray(trace['arms'][a]['sdk_tcp_world_m'])-np.asarray(nominal[a]))) for a in ('left','right')}
   self._log(event)
  except (KeyError,ValueError,TypeError) as exc:
   key=(kind,chunk)
   if getattr(self,'_last_public_trace_miss',None)!=key:
    self._last_public_trace_miss=key
    self._log({'event':'public_robot_kinematics_unavailable','chunk':chunk,'observation_kind':kind,
               'error_type':type(exc).__name__,'scope':'record-only public SDK diagnostic unavailable; never substitute inferred world pose or alter action'})
 def _contract_record(self,report):
  try:self.ledger.record(dict(report,wrapped_review_failures=copy.deepcopy(self._contract_failed_calls)))
  except Exception as exc:
   self._log({'event':'contract_error','chunk':self.chunk,'stage':'suggestion','error_type':type(exc).__name__,'scope':'record unavailable; native action/admission unchanged'})
 def _focus_miss(self,role,state,reason):
  event=self.focus_recovery.update(role,True,confirmed_grasp=bool(self.grasp_gate.confirmed),grippers=np.asarray(state)[[6,13]])
  event["trigger"]=reason;self._log({"event":"focus_recovery","chunk":self.chunk,**event})
  if event["replan"]:
   self.focus_reference=None;self.focus_wrists={};self.focus_point=None;self.focus_role=None;self.scene_plan=None
  return event
 def reset(self):
  self.last_indexed_nomination_chunk=None
  if hasattr(self,'ledger'):
   if self.ledger.current is not None:raise RuntimeError('single-episode registered runtime cannot reset after actions; preserve output and use new run')
   self._contract_failed_calls=[]
  super().reset();self.chunk=0;self.previous=None;self.feedback=None;self.feedback_updates=0;self.previous_head=None;self.previous_wrists={};self.grasp_gate=GraspEvidenceGate();self.target_gate=TargetReobserveGate();self.identity_reference=None;self.identity_role=None;self._log({'event':'reset'});self.source_track_point=None;self.source_track_role=None;self.observed_motion_previous=None;self.redetect_geometry_previous=None;self.focus_reference=None;self.focus_wrists={};self.focus_point=None;self.focus_role=None;self.scene_plan=None;self.focus_recovery=__import__("pi05_focus_recovery").FocusRecovery();self.rgbd_packet=None
  from pi05_attempt_history import AttemptHistory
  self.attempt_history=AttemptHistory()
  from pi05_visual_history import VisualHistory
  self.visual_history=VisualHistory()
  if self.dynamic_roles:
   self.roles_ready=False;self.multi_object=None;self.object_role,self.destination_role=validate_roles('source object','destination object');self.generic_source_role=self.object_role
  if self.multi_object_mode=="1":
   from pi05_multiobject_memory import MultiObjectMemory
   self.multi_object=MultiObjectMemory();self.object_role=self.generic_source_role
 def update_obs_batch(self,obs_list):
  if len(obs_list)!=1:raise ValueError('one environment required')
  if any('memguide_oracle' in obs for obs in obs_list):
   raise ValueError('privileged oracle inputs are forbidden in the production agent')
  raw=obs_list[0];self.raw=raw;self.observation_received_monotonic_s=time.monotonic()
  self._observation_serial+=1
  if self.previous is not None:
   self.feedback_updates+=1
   from pi05_bimanual_feedback import summarize
   self.feedback={'observed_updates':self.feedback_updates,'joint_state':np.asarray(raw['state']['left_arm_joint_state']).tolist(),
                  'bimanual_joint_observation':summarize(raw.get('state')),
                  'camera_sha256':hashlib.sha256(np.asarray(raw['vision']['cam_head']['color']).tobytes()).hexdigest(),
                  'interpretation':'observed proprioception and image hash; object outcome and causality unknown; joint positions do not establish grasp'}
   self._log({'event':'feedback','chunk':self.previous['chunk'],**self.feedback})
   self._trace_public_robot(raw,chunk=self.previous['chunk'],kind='policy_feedback_update',observed_update=self.feedback_updates)
  return super().update_obs_batch(obs_list)
 def _sampler(self,arm):
  if arm not in self.samplers:
   horizon=self.horizon;chain=self.chain;lo=self.lo;hi=self.hi;offset=self.jaw_offset
   start=0 if arm=="left" else 7
   def method(model,rng,observation,noise,strength,state,base,target3,cv,intrinsic,target_xy,reference,radius):
    from pi05_operational_region import operational_cost
    ref=decode_actions(jax.lax.stop_gradient(reference[0,:horizon]),state,lo,hi)[:,start:start+6]
    ref_rot=jax.vmap(lambda q:(base@link6_in_base(q,chain))[:3,:3])(ref)
    ref_rot=jax.lax.stop_gradient(ref_rot);ref=jax.lax.stop_gradient(ref)
    off=jnp.r_[jnp.asarray(offset),jnp.ones((1,))]
    def cost(x):
     joints=decode_actions(x[0,:horizon],state,lo,hi)[:,start:start+6]
     transforms=jax.vmap(lambda q:base@link6_in_base(q,chain))(joints)
     positions=(transforms@off)[:,:3]
     return operational_cost(positions,transforms[:,:3,:3],joints,ref_rot,ref,target3,radius)
    return sample_actions_guided(model,rng,observation,noise=noise,guidance_strength=strength,guidance_cost=cost,max_grad_norm=1.)
   self.samplers[arm]=nnx_utils.module_jit(types.MethodType(method,self.policy._model))
  return self.samplers[arm]
 def _agp_shadow_sampler(self,arm):
  horizon=self.horizon;chain=self.chain;lo=self.lo;hi=self.hi;offset=self.jaw_offset
  def method(model,rng,observation,noise,strength,state,base,reference,positions):
   from agp_flow_adapter import make_agp_flow_cost
   cost=make_agp_flow_cost(arm=arm,horizon=horizon,state=state,q01=lo,q99=hi,base=base,
          tcp_offset=offset,candidate=reference,reference_positions=positions,fk=link6_in_base,chain=chain,radius_m=AGP_GUIDANCE_RADIUS_M)
   return sample_actions_guided(model,rng,observation,noise=noise,guidance_strength=strength,guidance_cost=cost,max_grad_norm=1.)
  return nnx_utils.module_jit(types.MethodType(method,self.policy._model))
 def _source_candidate_prior(self,cal,state,candidate,im):
  if self.mode=='observation_guidance':return None
  from pi05_source_candidate_prior import summarize
  cam=np.asarray(cal['camera_to_world'],float);k=np.asarray(cal['intrinsic'],float);cv=np.diag([1.,-1.,-1.,1.])@np.linalg.inv(cam)
  paths={}
  for arm in ('left','right'):
   root=np.asarray(pose_matrix(cal[arm+'_root_world_wxyz']),np.float32)
   path=jaw_path(candidate[0,:self.horizon],state,self.lo,self.hi,self.chain,root,arm,self.jaw_offset)
   pixels,depth=project_path(path,cv,k)
   paths[arm]=np.column_stack((np.asarray(pixels),np.asarray(depth))).tolist()
  return summarize(paths,im.width,im.height)
 def get_action_batch(self,env_idx_list=None,**kwargs):
  if self.execution_enabled:self._finish_execution('next_action_chunk_requested')
  ids=env_idx_list or self._latest_env_idx_list
  if ids!=[0] or self.raw is None:raise ValueError('one current environment required')
  raw=self.raw
  if getattr(self,'v14_enabled',False):self.v14_budget.begin(int(raw.get('memguide_dispatch_counter',0)))
  cal=raw.get('memguide_calibration');obs=slice_stacked_obs(self.observation_window,0);state=np.asarray(obs['state'],np.float32)
  self._contract_capture(raw,cal,state)
  if self.chunk==0:
   save_first_rgb(raw['vision'],self.out)
   save_first_policy_fingerprint(raw['vision'],state,cal,raw.get('instruction'),self.out)
  inp=self.policy._input_transform(jax.tree.map(lambda x:x,obs));inp=jax.tree.map(lambda x:jnp.asarray(x)[None,...],inp);observation=model_lib.Observation.from_dict(inp)
  noise=jax.random.normal(jax.random.fold_in(jax.random.key(self.seed),self.chunk),(1,self.policy._model.action_horizon,self.policy._model.action_dim));rng=jax.random.key(0)
  candidate=self.policy._sample_actions(rng,observation,noise=noise);candidate.block_until_ready()
  physical=decode_policy_actions(self.policy,candidate,observation.state);chosen=physical[:self.horizon].copy()
  rgbd_error=None
  if self.rgbd_enabled:
   self.rgbd_packet=None
   try:self._prepare_rgbd(raw,cal,candidate,physical)
   except (ValueError,KeyError,TypeError,np.linalg.LinAlgError) as exc:
    rgbd_error=type(exc).__name__+': '+str(exc)[:200]
    self._log({'event':'rgbd_sensor_unavailable','chunk':self.chunk,'error':rgbd_error})
  if os.environ.get('MG_AGP_REALGUIDE_SHADOW')=='1' and self.chunk==0:
   # Development-only replay: match the saved policy observation and robot root
   # before using a precomputed planner reference. Never execute shadow actions.
   from agp_trajectory_cost import validate_reference
   from agp_flow_adapter import merge_selected_arm
   if not isinstance(cal,dict):raise ValueError('replay requires robot calibration')
   guide_path=Path(os.environ['MG_AGP_REPLAY_GUIDE'])
   state_path=Path(os.environ['MG_AGP_REPLAY_STATE'])
   manifest_path=Path(os.environ['MG_AGP_REPLAY_RGB_MANIFEST'])
   replay=json.loads(guide_path.read_text());guide=replay['guide']
   with np.load(state_path,allow_pickle=False) as saved:
    old_state=np.asarray(saved['state'],dtype=float)
   if old_state.shape != state.shape or not np.allclose(state,old_state,rtol=0,atol=1e-5):raise ValueError('replay public state mismatch')
   image_hash=hashlib.sha256(np.ascontiguousarray(raw['vision']['cam_head']['color']).tobytes()).hexdigest()
   expected_hash=json.loads(manifest_path.read_text())['views']['cam_head']['raw_sha256']
   # Diagnostic tolerance addresses sparse renderer quantization noise; it is
   # not a proof of an identical physical scene or task identity.
   image_differences={}
   for view in ('cam_head','cam_left_wrist','cam_right_wrist'):
    saved=np.asarray(Image.open(manifest_path.parent/('initial_'+view+'.png')).convert('RGB'),dtype=np.int16)
    current=np.asarray(raw['vision'][view]['color'],dtype=np.int16)
    if saved.shape != current.shape:raise ValueError('replay image shape mismatch: '+view)
    diff=np.max(np.abs(saved-current),axis=-1)
    stats={'mean_max_channel':float(diff.mean()),'max':int(diff.max()),'q9999':float(np.quantile(diff,.9999))}
    image_differences[view]=stats
    if stats['mean_max_channel']>1.5 or stats['q9999']>8 or stats['max']>16:
     raise ValueError('replay image differs beyond diagnostic tolerance: '+view)
   if guide.get('stage_guard',{}).get('ok') is not True:raise ValueError('AGP stage guard failed')
   from agp_reframe import reframe_shared
   old_left=np.asarray([[0.,-1.,0.,-.3],[1.,0.,0.,-.45],[0.,0.,1.,.765],[0.,0.,0.,1.]])
   old_right=old_left.copy();old_right[0,3]=.3
   current_bases={arm:pose_matrix(cal[arm+'_root_world_wxyz']) for arm in ('left','right')}
   reframed,frame_delta=reframe_shared(guide,{'left':old_left,'right':old_right},current_bases)
   base=jnp.asarray(current_bases['left'])
   replay_guide=copy.deepcopy(guide)
   for arm in ('left','right'):replay_guide['arms'][arm]['tcp_world']=reframed[arm]
   target=jnp.asarray(validate_reference(replay_guide,'left',self.horizon,.04));sample=self._agp_shadow_sampler('left')
   zero=sample(rng,observation,noise,jnp.asarray(0.),jnp.asarray(state),base,candidate,target);zero.block_until_ready()
   guided=sample(rng,observation,noise,jnp.asarray(.05),jnp.asarray(state),base,candidate,target);guided.block_until_ready()
   projected=merge_selected_arm(candidate,guided,arm='left',horizon=self.horizon)
   c=np.asarray(candidate);z=np.asarray(zero);g=np.asarray(guided);p=np.asarray(projected)
   np.savez_compressed(self.out/'agp_realguide_shadow.npz',candidate=c,zero=z,guided=g,projected=p,reference_world_m=np.asarray(target))
   self._log({'event':'agp_realguide_shadow','scope':'offline historical command and static planner, current matched RGB/state, unexecuted; not current agent decision',
              'zero_exact':bool(np.array_equal(c,z)),'max_normalized_delta':float(np.max(np.abs(p-c))),
              'executed':'unmodified candidate','horizon':self.horizon,'image_sha256':image_hash,
              'saved_image_sha256':expected_hash,'image_exact':image_hash==expected_hash,
              'image_differences':image_differences,'public_frame_alignment':frame_delta})
  report={'event':'chunk','chunk':self.chunk,'mode':self.mode,'candidate_seed_base':self.seed,'candidate_shape':list(candidate.shape),'executed_horizon':self.horizon,
          'execution_profile':self.execution_enabled,
          'feedback':self.feedback,'decision':None,'admission':'baseline' if self.mode=='baseline' else 'abstain','action_space':'absolute joint targets','candidate_observation_sha256':hashlib.sha256(np.asarray(raw['vision']['cam_head']['color']).tobytes()).hexdigest()}
  if self.mode!='baseline':
   try:
    if rgbd_error is not None:report.update(admission='required_rgbd_unavailable',sensor_error=rgbd_error)
    else:chosen,extra=self._decide(raw,cal,state,observation,noise,rng,candidate,physical,self.previous_head,self.previous_wrists);report.update(extra)
   except Exception as e:
    from pi05_v14_budget import BudgetUnavailable
    self.grasp_gate.update(None);report.update(admission='call_budget_exhausted' if isinstance(e,BudgetUnavailable) else 'error_abstain',error=type(e).__name__+': '+str(e)[:250])
   finally:
    if getattr(self,'v14_enabled',False):self.v14_budget.release()
    self.previous_head=np.asarray(raw['vision']['cam_head']['color'],dtype=np.uint8).copy()
    self.previous_wrists=snapshot_wrists(raw.get('vision',{}))
  if self.mode!='baseline':
   from pi05_decision_age import log_final_decision_age
   log_final_decision_age(observation_received_s=getattr(self,'observation_received_monotonic_s',None),admission=report['admission'],chunk=self.chunk,log=self._log)
  if getattr(self,'v14_enabled',False):
   from pi05_track_phase import update_phase
   update_phase(self.v14_latch, report)
   report.setdefault('target_mode_requested','comparison' if self.comparison_enabled and self.mode!='observation_guidance' else 'absolute')
   report.setdefault('target_mode_applied','absolute' if report['admission']=='agp_service_execution_accepted' else 'no_edit')
   report.setdefault('comparison_gate_ref',self.v14_gate_sha)
   report.setdefault('mode_fallback_reason','comparison_offline_gate_failed' if not self.comparison_enabled else None)
   report.setdefault('verification',{'verdict':'not_attempted','approved':False})
   report.setdefault('native_sampler_mode','native_C0')
   report['v14_scheduler']={'calls':self.v14_budget.calls,'credits':self.v14_budget.credits(),'tools':self.v14_budget.tools,'known_tokens':self.v14_budget.tokens,'unknown_usage_calls':self.v14_budget.unknown_usage}
  np.savez_compressed(self.out/('chunk_%04d.npz'%self.chunk),candidate=np.asarray(candidate),candidate_physical_native=physical,policy_state=np.asarray(observation.state),selected_physical=chosen,state=state,noise=np.asarray(noise))
  self._contract_record(report)
  self.attempt_history.record(report)
  if self.mode!="baseline":self.visual_history.record(self.chunk,raw["vision"]["cam_head"]["color"])
  self._log(report);self.previous={'chunk':self.chunk,'admission':report['admission'],'target':report.get('ground',{}).get('result',{}).get('candidates',[]),'decision':(report.get('decision') or {}).get('output'),'command':summarize_command(physical[:self.horizon],chosen,state)};self.feedback_updates=0;self.chunk+=1
  packed=[unpack_robot_state(chosen,self.action_type,self.robot_action_dim_info,source_type='obs')]
  if self.execution_enabled:self._begin_execution(report,physical[:len(chosen)],chosen,state)
  from pi05_dispatch_receipts import digest as command_digest
  self._log({'event':'contract_issued_commands','chunk':self.chunk-1,'command_hashes':[command_digest(x) for x in packed[0]],'issued_prefix':len(packed[0]),'scope':'server return payload, not client acknowledgement or achieved motion'})
  return packed
 def _decide(self,raw,cal,state,observation,noise,rng,candidate,physical,previous_head,previous_wrists):
  if not isinstance(cal,dict):raise ValueError('missing camera/robot calibration')
  im=Image.fromarray(np.asarray(raw['vision']['cam_head']['color'],np.uint8)).convert('RGB')
  use_source_context=os.environ.get('MG_SOURCE_CANDIDATE_PRIOR','0')=='1'
  source_prior=None;source_prior_ready=False
  if self.dynamic_roles and not self.roles_ready:
   if self.chunk%4:return physical[:self.horizon].copy(),{'admission':'task_roles_pending'}
   from pi05_infer_task_roles import infer
   if use_source_context:
    source_prior=self._source_candidate_prior(cal,state,candidate,im);source_prior_ready=True
    self._log({'event':'role_candidate_prior','chunk':self.chunk,'candidate_information_available':source_prior is not None,'prior':source_prior})
    roles=infer(self.agent,backend,raw.get('instruction'),np.asarray(im),candidate_context=True,candidate_prior=source_prior)
   else:roles=infer(self.agent,backend,raw.get('instruction'),np.asarray(im))
   self._log({'event':'task_role_review','chunk':self.chunk,**roles})
   if roles.get('status')!='selected_hypothesis':return physical[:self.horizon].copy(),{'admission':'task_roles_unavailable'}
   self.object_role=roles['source_role'];self.destination_role=roles['destination_role'];self.generic_source_role=self.object_role;self.roles_ready=True
   if roles['multiple_sources']:
    from pi05_multiobject_memory import MultiObjectMemory
    self.multi_object=MultiObjectMemory()
  cam=np.asarray(cal['camera_to_world'],float);k=np.asarray(cal['intrinsic'],float);cv=np.diag([1.,-1.,-1.,1.])@np.linalg.inv(cam)
  roots={a:np.asarray(pose_matrix(cal[a+'_root_world_wxyz']),np.float32) for a in ('left','right')}
  tool=ObservationTools({'head':{'rgb':im,'intrinsic_K':k,'extrinsic_cv':cv[:3]}},[],np.eye(4),ground_url=os.environ['MG_GROUND_URL'],perception_url='http://127.0.0.1:1')
  if getattr(self,'v14_enabled',False):
   from pi05_v14_budget import PacedTools
   tool=PacedTools(tool,self.v14_budget)
  alternative_verified_point=None
  if self.multi_object is not None and self.multi_object.active is None:
   from pi05_multiobject_memory import choose_unique_source
   memory_state=self.multi_object.snapshot()
   completed={**memory_state["completed"],**memory_state["abandoned"],**memory_state["deferred"]}
   if use_source_context:
    from pi05_source_candidate_prior import source_query
    if not source_prior_ready:source_prior=self._source_candidate_prior(cal,state,candidate,im)
    self._log({'event':'source_candidate_prior','chunk':self.chunk,'candidate_information_available':source_prior is not None,'prior':source_prior})
    selection_text=source_query(raw['instruction'],self.destination_role,completed,source_prior,source_hypothesis=self.object_role)
   else:
    selection_text=raw['instruction']+' Follow any order explicitly required by the task. Otherwise first manipulate the leftmost fully visible movable object outside the destination; the destination itself is never the object to pick. If no eligible object is visible mark none. Exclude previously completed or unresolved visual hypotheses: '+', '.join(sorted(completed))+'.'
   selection,_=tool.run({"tool":"qwen_ground","args":{"view":"head","text":selection_text}})
   candidates=(selection.get("result") or {}).get("candidates",[])
   label=choose_unique_source(candidates,self.destination_role,completed)
   if label is None and (memory_state["deferred"] or memory_state["abandoned"]) and os.environ.get("MG_ALTERNATIVE_SOURCE", "0") == "1":
    from pi05_alternative_source import propose_with_codex,agree
    try:
     proposal=propose_with_codex(im,raw["instruction"],self.destination_role,completed,binary=os.environ["MG_CODEX"])
     alt_selected=None;alt_candidates=[]
     if proposal is not None:
      alt_selected,_=tool.run({"tool":"qwen_ground","args":{"view":"head","text":"Locate the single "+proposal["label"]+" outside the "+self.destination_role+". Mark the requested source as target; if uncertain mark none."}})
      alt_candidates=(alt_selected.get("result") or {}).get("candidates",[])
      label=agree(proposal,alt_candidates,destination=self.destination_role,excluded=completed)
      if label is not None:
       alternative_verified_point=next(c['point_xy'] for c in alt_candidates if c.get('is_target') is True and str(c.get('label','')).strip().lower()==label.strip().lower())
     self._log({"event":"alternative_source_review","chunk":self.chunk,"proposal":proposal,"independent_candidates":alt_candidates,"accepted_label":label,"source_image_sha256":hashlib.sha256(np.ascontiguousarray(raw["vision"]["cam_head"]["color"]).tobytes()).hexdigest(),"scope":"unverified same-image visual hypotheses, not object identity, placement or safety truth"})
    except Exception as exc:
     self._log({"event":"alternative_source_review","chunk":self.chunk,"error_type":type(exc).__name__,"accepted_label":None,"scope":"visual review failed closed"})
   from pi05_distinct_source_binding import needs_binding
   if label is None and needs_binding(candidates,self.destination_role,allow_descriptive=os.environ.get('MG_SOURCE_CANDIDATE_PRIOR','0')=='1') and not memory_state["completed"] and not memory_state["deferred"] and not memory_state["abandoned"]:
    # Resolve a same-class ambiguity only with additional task-role, distinct
    # identity, descriptive and independent current-view grounding evidence.
    from pi05_distinct_source_binding import bind as bind_distinct_source
    def ground_role(text):
     result,_=tool.run({"tool":"qwen_ground","args":{"view":"head","text":text}})
     return (result.get("result") or {}).get("candidates",[])
    role_context={'candidate_context':True,'candidate_prior':source_prior} if use_source_context else {}
    binding=bind_distinct_source(self.agent,backend,im,candidates,raw["instruction"],self.destination_role,completed,ground_role,self.out/("distinct_source_pair_%04d.png"%self.chunk),**role_context)
    self._log({"event":"distinct_source_binding","chunk":self.chunk,"result":binding})
    if binding.get("status")=="selected_hypothesis":
     label=binding["label"];alternative_verified_point=binding["source_point_xy"]
   if os.environ.get('MG_INDEXED_NOMINATION','0')=='1' and label is None and not needs_binding(candidates,self.destination_role,allow_descriptive=True) and not memory_state["completed"] and not memory_state["deferred"] and not memory_state["abandoned"]:
    from pi05_distinct_source_binding import needs_nomination,nomination_due,nominate
    if needs_nomination(candidates,self.destination_role):
     due=nomination_due(self.chunk,state,confirmed_grasp=bool(self.grasp_gate.confirmed),held_seen=bool(memory_state['held_seen']),last_nomination_chunk=self.last_indexed_nomination_chunk)
     if due:
      self.last_indexed_nomination_chunk=self.chunk
      def ground_nominated_role(text):
       result,_=tool.run({'tool':'qwen_ground','args':{'view':'head','text':text}})
       return (result.get('result') or {}).get('candidates',[])
      context={'candidate_context':True,'candidate_prior':source_prior} if use_source_context else {}
      nomination=nominate(self.agent,backend,im,candidates,raw['instruction'],self.destination_role,completed,ground_nominated_role,self.out/('indexed_nomination_pair_%04d.png'%self.chunk),**context)
      self._log({'event':'indexed_source_nomination','chunk':self.chunk,'result':nomination,'candidate_information_available':source_prior is not None,'scope':'new source proposal only; all distinct identity, fresh grounding, later focus binding and native guidance checks remain'})
      if nomination.get('status')=='selected_hypothesis':
       label=nomination['label'];alternative_verified_point=nomination['source_point_xy']
     else:self._log({'event':'indexed_source_nomination','chunk':self.chunk,'status':'not_due_or_unsupported_holding_state','cadence_chunks':4,'scope':'optional source acquisition call scheduling; not an agent veto or empty-gripper confirmation'})
   revisit=False;revisit_abandoned=False
   if label is None and memory_state["deferred"]:
    selection,_=tool.run({"tool":"qwen_ground","args":{"view":"head","text":raw["instruction"]+" Revisit one visible unresolved object for its orientation and placement, never assume it is completed. Only these deferred object labels are eligible: "+", ".join(sorted(memory_state["deferred"]))+". If none visible mark none."}})
    candidates=(selection.get("result") or {}).get("candidates",[])
    candidate_label=choose_unique_source(candidates,self.destination_role,{**memory_state["completed"],**memory_state["abandoned"]})
    if candidate_label in memory_state["deferred"]:label=candidate_label;revisit=True
   if label is None and memory_state["abandoned"]:
    selection,_=tool.run({"tool":"qwen_ground","args":{"view":"head","text":raw["instruction"]+" Reobserve one visible unresolved source object to retry; do not assume it was completed. Only these unresolved labels are eligible: "+", ".join(sorted(memory_state["abandoned"]))+". The destination itself is never a source. If no eligible object is visible mark none."}})
    candidates=(selection.get("result") or {}).get("candidates",[])
    candidate_label=choose_unique_source(candidates,self.destination_role,{**memory_state["completed"],**memory_state["deferred"]})
    if candidate_label in memory_state["abandoned"]:label=candidate_label;revisit_abandoned=True
   if label is None:
    return physical[:self.horizon].copy(),{"admission":"multi_object_source_ambiguous","ground":selection,"multi_object_memory":self.multi_object.snapshot()}
   image_hash=hashlib.sha256(np.ascontiguousarray(raw["vision"]["cam_head"]["color"]).tobytes()).hexdigest()
   if alternative_verified_point is None:
    picked=self.multi_object.select(label,image_hash=image_hash,matching_candidates=1,revisit_deferred=revisit,revisit_abandoned=revisit_abandoned)
    if picked.get("status")!="selected_hypothesis":
     return physical[:self.horizon].copy(),{"admission":"multi_object_source_rejected","ground":selection,"multi_object_memory":self.multi_object.snapshot()}
    self._log({"event":"multi_object_source_selected","chunk":self.chunk,"label":label,"source_image_sha256":image_hash,"revisit_abandoned":revisit_abandoned,"scope":"tool-selected visual hypothesis, not object identity proof"})
   self.object_role=label
  target_role=self.destination_role if self.grasp_gate.confirmed else self.object_role
  from pi05_source_track_hint import track_hint
  hint={'status':'unavailable','reason':'no_previous_track'}
  if self.source_track_role==target_role and self.source_track_point is not None and previous_head is not None:
   hint=track_hint(previous_head,np.asarray(raw['vision']['cam_head']['color'],dtype=np.uint8),self.source_track_point)
   hint['previous_rgb_sha256']=hashlib.sha256(np.ascontiguousarray(previous_head).tobytes()).hexdigest()
   hint['current_rgb_sha256']=hashlib.sha256(np.ascontiguousarray(raw['vision']['cam_head']['color']).tobytes()).hexdigest()
  self.source_track_point=hint.get('point_xy') if hint.get('status')=='unverified_hint' else None
  self.source_track_role=target_role
  ground,_=tool.run({'tool':'qwen_ground','args':{'view':'head','text':raw['instruction']+' Current visible focus: '+target_role+'.'}})
  candidates=ground['result']['candidates']
  # Same-pixel, different-label hypotheses need a fresh explicit re-ground.
  from pi05_crosslabel_reground import conflicting_labels, retry_valid
  initial_hits=select_target(candidates,target_role,self.object_role,self.destination_role)
  conflicts=conflicting_labels(candidates,initial_hits)
  if conflicts:
   try:
    retry,_=tool.run({'tool':'qwen_ground','args':{'view':'head','text':'The focus '+str(target_role)[:80]+' and '+', '.join(conflicts)[:160]+' were assigned the same pixel. Reinspect the original image and identify distinct visible object points; abstain if uncertain. Task: '+raw['instruction']}})
    revised=retry['result']['candidates']; revised_hits=select_target(revised,target_role,self.object_role,self.destination_role)
    accepted=retry_valid(revised,revised_hits,conflicts)
    self._log({'event':'crosslabel_reground','chunk':self.chunk,'conflicting_labels':conflicts,'accepted':accepted,'scope':'pixel disambiguation only; identity remains unverified'})
    if not accepted:
     self.grasp_gate.update(None)
     return physical[:self.horizon].copy(),{'admission':'crosslabel_point_conflict','ground':ground,'target_role':target_role,'grasp_confirmed':False}
    ground=retry; candidates=revised
   except Exception as e:
    self._log({'event':'crosslabel_reground_error','chunk':self.chunk,'error':type(e).__name__})
    self.grasp_gate.update(None)
    return physical[:self.horizon].copy(),{'admission':'crosslabel_reground_error','ground':ground,'target_role':target_role,'grasp_confirmed':False}
  try:
   diagnostic=audit_candidates(candidates,raw["vision"]["cam_head"]["depth"],k,cv,self.target_gate.last if self.target_gate.role==target_role else None)
   self._log({"event":"candidate_depth_audit","chunk":self.chunk,"role":target_role,**diagnostic})
  except Exception as e:
   self._log({"event":"candidate_depth_audit_error","chunk":self.chunk,"error":type(e).__name__})
  hits=select_target(candidates,target_role,self.object_role,self.destination_role)
  # Same-class source/destination need a task-grounded initial role plan.
  scene_role_index=None
  if os.environ.get("MG_SCENE_ROLES","0")=="1" and self.object_role.split()[-1]==self.destination_role.split()[-1]:
   if self.scene_plan is None:
    from pi05_scene_roles import select as select_scene_roles
    selected=select_scene_roles(self.agent,backend,im,candidates,raw["instruction"])
    self._log({"event":"scene_role_plan","chunk":self.chunk,"result":selected})
    if selected.get("status")!="selected_hypothesis":
     return physical[:self.horizon].copy(),{"admission":"scene_role_plan_unavailable","ground":ground}
    expected_class=self.object_role.split()[-1]
    from pi05_scene_roles import role_class_matches
    if any(not role_class_matches(candidates[selected[key]].get("label",""), expected_class, destination=(key=="destination_index")) for key in ("source_index","destination_index")):
     return physical[:self.horizon].copy(),{"admission":"scene_role_class_mismatch","ground":ground}
    self.scene_plan={"source_point":candidates[selected["source_index"]]["point_xy"],"destination_point":candidates[selected["destination_index"]]["point_xy"],"source_reference":marked(im,candidates[selected["source_index"]]["point_xy"]),"destination_reference":marked(im,candidates[selected["destination_index"]]["point_xy"]),"scope":"agent visual role hypotheses"}
    scene_role_index=selected["source_index"] if target_role==self.object_role else selected["destination_index"]
   elif self.focus_role!=target_role:
    from pi05_focus_binding import proposal as focus_proposal
    key="source" if target_role==self.object_role else "destination"
    anchor=focus_proposal(candidates,self.scene_plan[key+"_point"],target_role.split()[-1])
    if anchor is None:return physical[:self.horizon].copy(),{"admission":"scene_role_anchor_unavailable","ground":ground,"focus_recovery":self._focus_miss(target_role,state,"scene_role_anchor_unavailable")}
    reference=marked(im,candidates[anchor["index"]]["point_xy"])
    verified=check_identity(self.agent,backend,self.scene_plan[key+"_reference"],reference,target_role,self.out/("scene_role_pair_%04d.png"%self.chunk))
    self._log({"event":"scene_role_recheck","chunk":self.chunk,"role":key,"result":verified})
    if verified.get("same_object") is not True:return physical[:self.horizon].copy(),{"admission":"scene_role_identity_unconfirmed","ground":ground,"focus_recovery":self._focus_miss(target_role,state,"scene_role_identity_unconfirmed")}
    scene_role_index=anchor["index"]
   if scene_role_index is not None:hits=[candidates[scene_role_index]]
  if alternative_verified_point is not None:
   from pi05_alternative_source import same_frame_point_agrees
   point_agrees=same_frame_point_agrees(alternative_verified_point,hits)
   self._log({"event":"alternative_source_binding","chunk":self.chunk,"reference_point_xy":alternative_verified_point,"later_candidates":hits,"same_frame_point_agrees":point_agrees,"scope":"pixel proximity only, not object identity or safety truth"})
   if not point_agrees:
    self.object_role=self.generic_source_role
    return physical[:self.horizon].copy(),{"admission":"alternative_source_point_drift","ground":ground,"multi_object_memory":self.multi_object.snapshot()}
   picked=self.multi_object.select(target_role,image_hash=image_hash,matching_candidates=1)
   if picked.get("status")!="selected_hypothesis":
    self.object_role=self.generic_source_role
    return physical[:self.horizon].copy(),{"admission":"multi_object_source_rejected","ground":ground,"multi_object_memory":self.multi_object.snapshot()}
   self._log({"event":"multi_object_source_selected","chunk":self.chunk,"label":target_role,"source_image_sha256":image_hash,"revisit_abandoned":False,"scope":"point-bound visual hypothesis, not object identity proof"})
  if len(hits)!=1:
   if self.multi_object is not None and target_role==self.object_role and not self.grasp_gate.confirmed:
    image_hash=hashlib.sha256(np.ascontiguousarray(raw["vision"]["cam_head"]["color"]).tobytes()).hexdigest()
    self.multi_object.target_verified()
    lost=self.multi_object.target_missing(image_hash)
    self._log({"event":"multi_object_target_missing","chunk":self.chunk,"result":lost,"memory":self.multi_object.snapshot()})
    if lost.get("status")=="released_unresolved":
     self.object_role=self.generic_source_role;self.target_gate=TargetReobserveGate();self.identity_reference=None;self.identity_role=None;self.source_track_point=None;self.source_track_role=None;self.observed_motion_previous=None;self.redetect_geometry_previous=None
   self.grasp_gate.update(None)
   return physical[:self.horizon].copy(),{'admission':'target_ambiguous','ground':ground,'target_role':target_role,'grasp_confirmed':False}
  if self.multi_object is not None and target_role==self.object_role:self.multi_object.target_seen()
  # A nearby alternative remains a hypothesis; it must pass an independent
  # image-pair identity check and the ordinary current role/point checks below.
  if self.identity_reference is not None and self.identity_role==target_role and self.target_gate.role==target_role:
   try:
    audit=audit_candidates(candidates,raw["vision"]["cam_head"]["depth"],k,cv,self.target_gate.last)
    selected_index=next(i for i,c in enumerate(candidates) if c is hits[0])
    proposal=propose_alternative(audit,candidates,selected_index,target_role.split()[-1])
    if proposal is not None:
     alternative=candidates[proposal["index"]]
     target_image=marked(im,alternative["point_xy"])
     verification=check_identity(self.agent,backend,self.identity_reference,target_image,target_role,self.out/("association_pair_%04d.png"%self.chunk))
     accepted=verification.get("same_object") is True
     self._log({"event":"association_proposal","chunk":self.chunk,"proposal":proposal,"identity":verification,"accepted":accepted})
     if accepted: hits=[alternative]
   except Exception as e:
    self._log({"event":"association_error","chunk":self.chunk,"error":type(e).__name__})
  focus_binding=None
  if self.focus_reference is not None and self.focus_role==target_role:
   from pi05_focus_binding import proposal as focus_proposal
   focus_candidate=focus_proposal(candidates,self.focus_point,target_role.split()[-1])
   if focus_candidate is None:
    from pi05_focus_binding import identity_fallback
    focus_binding=identity_fallback(hits,lambda hit: check_identity(self.agent,backend,self.focus_reference,marked(im,hit["point_xy"]),target_role,self.out/("focus_fallback_pair_%04d.png"%self.chunk),prior_wrists=self.focus_wrists,current_wrists=snapshot_wrists(raw.get('vision',{}))))
    self._log({"event":"focus_identity_fallback","chunk":self.chunk,"result":focus_binding})
    if not focus_binding["accepted"]:
     return physical[:self.horizon].copy(),{"admission":"focus_binding_unavailable","ground":ground,"focus_binding":focus_binding,"target_role":target_role,"focus_recovery":self._focus_miss(target_role,state,"focus_binding_unavailable")}
    associated=hits[0]
   else:
    associated=candidates[focus_candidate["index"]]
   if associated is not hits[0]:
    checked=check_identity(self.agent,backend,self.focus_reference,marked(im,associated["point_xy"]),target_role,self.out/("focus_pair_%04d.png"%self.chunk),prior_wrists=self.focus_wrists,current_wrists=snapshot_wrists(raw.get('vision',{})))
    focus_binding={"proposal":focus_candidate,"identity":checked,"detector_selected_point":hits[0]["point_xy"],"scope":"visual identity hypothesis only"}
    if checked.get("same_object") is not True:
     return physical[:self.horizon].copy(),{"admission":"focus_identity_unconfirmed","ground":ground,"focus_binding":focus_binding,"target_role":target_role,"focus_recovery":self._focus_miss(target_role,state,"focus_identity_unconfirmed")}
    hits=[associated]
  self.focus_recovery.update(target_role,False,confirmed_grasp=bool(self.grasp_gate.confirmed),grippers=np.asarray(state)[[6,13]])
  target=np.asarray(hits[0]['point_xy'],np.float32);x,y=map(float,target)
  if self.source_track_point is None:self.source_track_point=[x,y]
  from pi05_observed_motion_hint import summarize as summarize_observed_motion
  motion_hint={'status':'unavailable','reason':'no_reliable_observation'}
  try:
   if target_role!=self.object_role or (hint.get('status')!='unverified_hint' and hint.get('reason')!='no_previous_track'):
    raise ValueError('source_track_unavailable')
   measured=depth_target(raw['vision']['cam_head']['depth'],self.source_track_point,k,cv)
   off=jnp.r_[jnp.asarray(self.jaw_offset),jnp.ones((1,))]
   jaws={}
   for side,start in (('left',0),('right',7)):
    jaw=np.asarray((jnp.asarray(roots[side])@link6_in_base(jnp.asarray(state[start:start+6]),self.chain)@off)[:3],dtype=float)
    if jaw.shape!=(3,) or not np.isfinite(jaw).all():raise ValueError('invalid_jaw')
    jaws[side]=jaw.tolist()
   rgb_hash=hashlib.sha256(np.ascontiguousarray(raw['vision']['cam_head']['color']).tobytes()).hexdigest()
   depth_hash=hashlib.sha256(np.ascontiguousarray(raw['vision']['cam_head']['depth']).tobytes()).hexdigest()
   state_hash=hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest()
   depth_array=np.asarray(raw['vision']['cam_head']['depth']);px,py=np.rint(np.asarray(self.source_track_point)).astype(int)
   geom_dir=self.out/'observed_geometry';geom_dir.mkdir(exist_ok=True)
   geom_file=geom_dir/('frame_%04d.npz'%self.chunk)
   with geom_file.open('xb') as fh:
    np.savez_compressed(fh,depth_patch=depth_array[py-1:py+2,px-1:px+2],pixel_xy=np.asarray(self.source_track_point),intrinsic=k,world_to_cv=cv,state=state,left_root=roots['left'],right_root=roots['right'])
   current_motion={'chunk':int(self.chunk),'role':target_role,'surface_world_m':measured['world_xyz'],'jaws_world_m':jaws,'rgb_sha256':rgb_hash,'depth_sha256':depth_hash,'state_sha256':state_hash,'geometry_file':geom_file.name,'geometry_sha256':hashlib.sha256(geom_file.read_bytes()).hexdigest()}
   motion_hint=summarize_observed_motion(self.observed_motion_previous,current_motion)
   self.observed_motion_previous=current_motion
  except (KeyError,ValueError,TypeError,np.linalg.LinAlgError):
   self.observed_motion_previous=None
  # Independent detections may refer to different objects or surface points.
  redetect_hint={'status':'unavailable','reason':'invalid_geometry'}
  try:
   if target_role!=self.object_role:raise ValueError('not_source_role')
   point=np.asarray(hits[0]['point_xy'],dtype=float)
   measured=depth_target(raw['vision']['cam_head']['depth'],point,k,cv)
   off=jnp.r_[jnp.asarray(self.jaw_offset),jnp.ones((1,))]
   jaws={}
   for side,start in (('left',0),('right',7)):
    jaw=np.asarray((jnp.asarray(roots[side])@link6_in_base(jnp.asarray(state[start:start+6]),self.chain)@off)[:3],dtype=float)
    if jaw.shape!=(3,) or not np.isfinite(jaw).all():raise ValueError('invalid_jaw')
    jaws[side]=jaw.tolist()
   depth_array=np.asarray(raw['vision']['cam_head']['depth']);px,py=np.rint(point).astype(int)
   geom_dir=self.out/'redetect_geometry';geom_dir.mkdir(exist_ok=True)
   geom_file=geom_dir/('frame_%04d.npz'%self.chunk)
   with geom_file.open('xb') as fh:
    np.savez_compressed(fh,depth_patch=depth_array[py-1:py+2,px-1:px+2],pixel_xy=point,intrinsic=k,world_to_cv=cv,state=state,left_root=roots['left'],right_root=roots['right'])
   current={'chunk':int(self.chunk),'role':target_role,'surface_world_m':measured['world_xyz'],'jaws_world_m':jaws,'rgb_sha256':hashlib.sha256(np.ascontiguousarray(raw['vision']['cam_head']['color']).tobytes()).hexdigest(),'depth_sha256':hashlib.sha256(np.ascontiguousarray(depth_array).tobytes()).hexdigest(),'state_sha256':hashlib.sha256(np.ascontiguousarray(state).tobytes()).hexdigest(),'geometry_file':geom_file.name,'geometry_sha256':hashlib.sha256(geom_file.read_bytes()).hexdigest()}
   redetect_hint=summarize_observed_motion(self.redetect_geometry_previous,current)
   redetect_hint['scope']='independent detections; identity and sampled surface may change, not proof of progress, grasp, contact, or safety'
   redetect_hint['source']='independent_detector_each_frame'
   self.redetect_geometry_previous=current
  except (KeyError,ValueError,TypeError,np.linalg.LinAlgError):
   self.redetect_geometry_previous=None
  if not (0<=x<im.width and 0<=y<im.height):raise ValueError('target outside image')
  xy={};canvas=im.copy();alternative_annotations=mark_alternatives(canvas,candidates,target);draw=ImageDraw.Draw(canvas)
  for arm,color in (('left','yellow'),('right','cyan')):
   path=jaw_path(candidate[0,:self.horizon],state,self.lo,self.hi,self.chain,roots[arm],arm,self.jaw_offset);p,z=project_path(path,cv,k);p=np.asarray(p);z=np.asarray(z)
   if not np.isfinite(p).all() or np.any(z<=1e-4):raise ValueError('invalid candidate projection')
   xy[arm]=p;points=[tuple(map(float,v)) for v in p]
   if self.mode!='observation_guidance':
    draw.line(points,fill=color,width=3);u,v=points[-1];draw.ellipse((u-5,v-5,u+5,v+5),fill=color)
  box=(max(0,int(x-48)),max(0,int(y-48)),min(im.width,int(x+48)),min(im.height,int(y+48)));draw.rectangle(box,outline='red',width=2);draw_target_crosshair(draw,x,y)
  crop=mark_crop_point(im.crop(box).resize((320,320),Image.Resampling.NEAREST),box,x,y);views=raw.get('vision',{});wrists={}
  for side in ('left','right'):
   v=views.get('cam_'+side+'_wrist')
   wrists[side]=v.get('color',v.get('rgb')) if isinstance(v,dict) else v
  png,previous_available=compose_feedback_panel(canvas,crop,previous_head,wrists,box,previous_wrists)
  png,visual_history_meta=self.visual_history.append(png)
  (self.out/('agent_%04d.png'%self.chunk)).write_bytes(png)
  request={'target_role':target_role,'source_role':self.object_role,'destination_role':self.destination_role,'grasp_confirmed_before_decision':self.grasp_gate.confirmed,'previous_observation_available':previous_available,'previous_wrist_available':sorted(previous_wrists),'task':raw['instruction'],'candidate_horizon':self.horizon,'ground':ground,'feedback':self.feedback,'joint_observation_comparison':compare_observation_to_command(state,self.previous),'memory':self.previous,'scope':'simulated candidate; target depth and contact unknown'}
  try:
   initial_surface=depth_target(raw["vision"]["cam_head"]["depth"],target,k,cv)["world_xyz"]
   tcp_base={}
   for side,start_index in (("left",0),("right",7)):
    transform=np.asarray(link6_in_base(jnp.asarray(state[start_index:start_index+6]),self.chain))
    tcp_base[side]=(transform@np.r_[self.jaw_offset,1.])[:3].tolist()
   candidate_ends={}
   for side,start_index in (("left",0),("right",7)):
    end_transform=np.asarray(link6_in_base(jnp.asarray(physical[self.horizon-1,start_index:start_index+6]),self.chain))
    candidate_ends[side]=(end_transform@np.r_[self.jaw_offset,1.])[:3].tolist()
   request["action_geometry"]={"candidate_tcp_end_base_m":candidate_ends,"tcp_base_m":tcp_base,"surface_base_m":{side:(np.linalg.inv(roots[side])@np.r_[initial_surface,1.])[:3].tolist() for side in ("left","right")},"surface_scope":"depth surface hypothesis; not verified contact or identity","tcp_offset_link6_m":self.jaw_offset.tolist(),"frame":"each arm base"}
  except (KeyError,ValueError,np.linalg.LinAlgError):
   return physical[:self.horizon].copy(),{"admission":"action_geometry_unavailable"}
  if focus_binding is not None:request["focus_binding"]=focus_binding
  if self.scene_plan is not None:request["scene_roles"]={"source_point_xy":self.scene_plan["source_point"],"destination_point_xy":self.scene_plan["destination_point"],"scope":"initial visual role hypotheses; positions may become stale"}
  hint['target_role']=target_role
  if self.multi_object is not None:request["multi_object_memory"]=self.multi_object.snapshot()
  request["attempt_history"]=self.attempt_history.snapshot(target_role)
  if os.environ.get("MG_AGP_GAP","0") == "1":
   from pi05_agp_gap import review_wrists
   request["agp_wrist_gap"]=review_wrists(raw.get("vision",{}))
  request["visual_history"]={"frames":visual_history_meta,"scope":"past policy-visible head observations only; camera/occlusion may change, no implied grasp, identity or motion truth"}
  request['visible_alternative_annotations']=alternative_annotations
  request['source_track_hint']=hint
  request['observed_relative_motion']=motion_hint
  request['redetected_geometry_hypothesis']=redetect_hint
  from pi05_control_inputs import review_inputs
  if getattr(self,'v14_enabled',False):request['intervention_ledger']=copy.deepcopy(self.ledger.recent)
  request=review_inputs(request,self.mode)
  with (self.out/('request_%04d.json'%self.chunk)).open('x') as f:json.dump(request,f,allow_nan=False)
  from pi05_decision_age import review_with_age
  decision=review_with_age(review=self.agent,request=request,image=png,effort='low',observation_received_s=getattr(self,'observation_received_monotonic_s',None),log=lambda row:self._log(dict(row,chunk=self.chunk))); d=decision.get('output') if decision.get('status')=='ok' else None
  correction=None;correction_history=[];first_decision=decision;original_point=hits[0]['point_xy']
  # Permit at most two proposals; every proposed point receives its own visual recheck.
  for refinement in range(2):
   if not isinstance(d,dict) or target_point_supported(d):break
   proposed,correction_source=choose_correction(d.get('corrected_target_crop_xy'),d.get('corrected_target_head_xy'),box,im.width,im.height)
   if proposed is None:break
   target=np.asarray(proposed,np.float32);x,y=map(float,target)
   canvas2=im.copy();refined_annotations=mark_alternatives(canvas2,candidates,target);draw2=ImageDraw.Draw(canvas2)
   for arm,color in (('left','yellow'),('right','cyan')):
    points=[tuple(map(float,v)) for v in xy[arm]]
    if self.mode!='observation_guidance':
     draw2.line(points,fill=color,width=3);u,v=points[-1];draw2.ellipse((u-5,v-5,u+5,v+5),fill=color)
   box=(max(0,int(x-48)),max(0,int(y-48)),min(im.width,int(x+48)),min(im.height,int(y+48)))
   crop=mark_crop_point(im.crop(box).resize((320,320),Image.Resampling.NEAREST),box,x,y)
   draw2.rectangle(box,outline='red',width=2);draw_target_crosshair(draw2,x,y)
   png2,_=compose_feedback_panel(canvas2,crop,previous_head,wrists,box,previous_wrists)
   png2,_=self.visual_history.append(png2)
   (self.out/('agent_refine_%04d_%d.png'%(self.chunk,refinement))).write_bytes(png2)
   request2=dict(request);request2['visible_alternative_annotations']=refined_annotations;request2['proposed_target_xy']=proposed;request2['point_recheck']='The crosshair is now at your proposed corrected image pixel. Independently recheck whether this exact point is on the requested target before deciding whether to intervene.'
   decision=review_with_age(review=self.agent,request=request2,image=png2,effort='low',observation_received_s=getattr(self,'observation_received_monotonic_s',None),log=lambda row:self._log(dict(row,chunk=self.chunk))); d=decision.get('output') if decision.get('status')=='ok' else None
   correction_history.append({'source':correction_source,'proposed_point_xy':proposed,'decision_status':decision.get('status'),'target_point_on_target':d.get('target_point_on_target') if isinstance(d,dict) else None})
  if correction_history:
   correction={'source':correction_history[0]['source'],'first_decision':first_decision,'original_point_xy':original_point,'proposed_point_xy':correction_history[-1]['proposed_point_xy'],'second_decision_status':correction_history[0]['decision_status'],'history':correction_history,'scope':'model-proposed pixel, repeated model checks; not independent ground truth'}
  from pi05_decision_schema import valid_review
  valid=valid_review(d)
  if valid and d.get("target_visible") is True and target_point_supported(d):
   self.focus_reference=marked(im,target);self.focus_wrists=snapshot_wrists(raw.get('vision',{}));self.focus_point=target.tolist();self.focus_role=target_role
  evidence=d.get('grasp_visual') if valid and previous_available else None
  confirmed=self.grasp_gate.update(evidence)
  phase_info={'target_source':'current_detector_point_with_model_recheck' if not correction else 'model_corrected_current_view_point_with_recheck','veto_reason':d.get('reason') if isinstance(d,dict) and d.get('intervene') is False else None,'target_point_correction':correction,'target_role':target_role,'grasp_confirmed':confirmed,'grasp_visual':evidence,'grasp_confirmation_scope':'model visual hypothesis, not physical ground truth'}
  if self.multi_object is not None:
   pv=d.get("placement_visual") if isinstance(d,dict) else None
   if isinstance(pv,dict):
    keys=("identity_consistent","visibly_held","inside_destination","gripper_separated","stationary")
    if set(pv)==set(keys) and all(pv[k] is None or type(pv[k]) is bool for k in keys):
     image_hash=hashlib.sha256(np.ascontiguousarray(raw["vision"]["cam_head"]["color"]).tobytes()).hexdigest()
     visual=dict(pv)
     if visual["visibly_held"] is True and not confirmed:visual["visibly_held"]=None
     memory_result=self.multi_object.observe(label=self.multi_object.active,image_hash=image_hash,**visual)
     self._log({"event":"multi_object_observation","chunk":self.chunk,"result":memory_result,"memory":self.multi_object.snapshot()})
     phase_info["multi_object_memory"]=self.multi_object.snapshot()
     if memory_result.get("status") in ("placed_hypothesis","deferred_unverified"):
      self.object_role=self.generic_source_role;self.grasp_gate=GraspEvidenceGate();self.target_gate=TargetReobserveGate();self.identity_reference=None;self.identity_role=None;self.source_track_point=None;self.source_track_role=None;self.observed_motion_previous=None;self.redetect_geometry_previous=None
      return physical[:self.horizon].copy(),{"admission":"multi_object_reobserve_after_resolution","ground":ground,"decision":decision,**phase_info}

  if self.multi_object is not None and target_role==self.object_role:
   image_hash=hashlib.sha256(np.ascontiguousarray(raw["vision"]["cam_head"]["color"]).tobytes()).hexdigest()
   point_on=d.get("target_point_on_target") if isinstance(d,dict) else None
   unverified=self.multi_object.review_target_point(valid=(valid and not confirmed),point_on_target=point_on,image_hash=image_hash)
   self._log({"event":"multi_object_target_unverified","chunk":self.chunk,"result":unverified,"memory":self.multi_object.snapshot()})
   if unverified.get("status")=="released_unresolved":
    self.object_role=self.generic_source_role;self.target_gate=TargetReobserveGate();self.identity_reference=None;self.identity_role=None;self.source_track_point=None;self.source_track_role=None;self.observed_motion_previous=None;self.redetect_geometry_previous=None
    return physical[:self.horizon].copy(),{"admission":"multi_object_unverified_reobserve","ground":ground,"decision":decision,"multi_object_memory":self.multi_object.snapshot()}
  if target_role==self.destination_role and not confirmed:return physical[:self.horizon].copy(),{'admission':'grasp_evidence_lost','ground':ground,'decision':decision,**phase_info}
  available_veto_sources={'current_head'}
  if any(v is not None for v in wrists.values()):available_veto_sources.add('current_wrist')
  if previous_available:available_veto_sources.add('observation_history')
  if request.get('candidate_information_available') is True:available_veto_sources.add('candidate_preview')
  phase_info['available_veto_sources']=sorted(available_veto_sources)
  if not valid:return physical[:self.horizon].copy(),{'admission':'invalid_review_shape','ground':ground,'decision':decision,**phase_info}
  if self.approach_only and d.get('phase')!='approach':
   return physical[:self.horizon].copy(),{'admission':'approach_only_native_handoff','ground':ground,'decision':decision,
          'handoff_scope':'this decision; a later source-linked observable approach may be reviewed',**phase_info}
  if d['intervene'] is False:
   from pi05_contract_record import validated_veto
   veto=validated_veto(d,candidate_visible=request.get('candidate_information_available') is True,available_sources=available_veto_sources)
   return physical[:self.horizon].copy(),{'admission':'agent_veto' if veto else 'invalid_agent_veto','veto_evidence_validation':veto,'ground':ground,'decision':decision,**phase_info}
  if d.get('veto_category') is not None or d.get('veto_evidence') is not None:return physical[:self.horizon].copy(),{'admission':'contradictory_veto_fields','ground':ground,'decision':decision,**phase_info}
  if not d['target_visible']:return physical[:self.horizon].copy(),{'admission':'target_not_visible','ground':ground,'decision':decision,**phase_info}
  if d['arm']=='none' or d['strength'] not in (1,5):return physical[:self.horizon].copy(),{'admission':'invalid_guidance_request','ground':ground,'decision':decision,**phase_info}
  if not target_point_supported(d):return physical[:self.horizon].copy(),{'admission':'target_point_unverified','ground':ground,'decision':decision,**phase_info}
  try:
   sensor=depth_target(raw['vision']['cam_head']['depth'],target,k,cv)
  except (KeyError,ValueError,np.linalg.LinAlgError) as e:
   return physical[:self.horizon].copy(),{'admission':'depth_unreliable','error':str(e)[:200],'ground':ground,'decision':decision,**phase_info}
  target3=np.asarray(sensor['world_xyz'],np.float32)
  if self.execution_enabled:phase_info['execution_surface_pixel_xy']=np.asarray(target,float).tolist()
  observed_hash=hashlib.sha256(np.asarray(raw['vision']['cam_head']['color']).tobytes()).hexdigest()
  old_gate=copy.deepcopy(self.target_gate)
  gate=self.target_gate.check(target_role,target3,observed_hash,self.chunk)
  phase_info['target_reobserve']=gate
  current_identity=marked(im,target)
  if gate['accepted'] and gate['reason'] in ('reobserved_consistent_jump','three_frame_consistent_motion'):
   try:
    identity=check_identity(self.agent,backend,self.identity_reference if self.identity_role==target_role else None,current_identity,target_role,self.out/('identity_pair_%04d.png'%self.chunk))
   except Exception:
    self.target_gate=old_gate
    raise
   phase_info['target_identity_recheck']=identity
   if identity.get('same_object') is not True:
    self.target_gate=old_gate
    return physical[:self.horizon].copy(),{'admission':'target_identity_unconfirmed','ground':ground,'decision':decision,'depth_sensor':sensor,**phase_info}
  if not gate['accepted']:
   return physical[:self.horizon].copy(),{'admission':'target_displacement_unconfirmed','ground':ground,'decision':decision,'depth_sensor':sensor,**phase_info}
  self.identity_reference=current_identity;self.identity_role=target_role
  arm=d["arm"];c=physical[:self.horizon];start=0 if arm=="left" else 7
  if correction_history:
   return c.copy(),{"admission":"action_reobserve_after_point_correction", "ground":ground,"decision":decision,**phase_info}
  if self.point_enabled:
   from pi05_point_tool import execute
   return execute(self,raw=raw,cal=cal,state=state,observation=observation,noise=noise,rng=rng,
       candidate=candidate,physical=physical,decision=d,keypoint_world_m=target3,pixel_xy=target,
       evidence=dict(phase_info,ground=ground,depth_sensor=sensor),review=decision)
  try:
   from pi05_agent_tcp_action import target as tcp_action_target
   action=tcp_action_target(d.get("tcp_delta_base_m"),tcp_base[arm],roots[arm])
   target3=np.asarray(action["tcp_goal_world_m"],np.float32)
   projected,z_action=project_path(jnp.asarray(target3[None,:]),cv,k)
   target=np.asarray(projected[0],dtype=float)
   if not np.isfinite(target).all() or float(z_action[0])<=1e-4 or not (0<=target[0]<im.width and 0<=target[1]<im.height):raise ValueError("action_projection_invalid")
   phase_info["agent_tcp_action"]=action
  except (TypeError,ValueError,KeyError,IndexError):
   return c.copy(),{"admission":"invalid_agent_tcp_action","ground":ground,"decision":decision,**phase_info}

  if os.environ.get('MG_AGP_SERVICE_SHADOW')=='1':
   # The execution variant only attempts unconfirmed open-gripper approach.
   # Open grippers do not prove no object is held; this is simulation-only.
   if os.environ.get('MG_AGP_SERVICE_EXECUTE')=='1' and (state[6]<.9 or state[13]<.9 or self.grasp_gate.confirmed or d.get('phase') not in ('approach','grasp')):
    return c.copy(),{'admission':'agp_service_pregrasp_unavailable','ground':ground,'decision':decision,**phase_info}
   try:
    from agp_planner_client import request_plan
    from agp_trajectory_cost import validate_reference
    from agp_flow_adapter import merge_selected_arm
    def current_id():
     current=slice_stacked_obs(self.observation_window,0)
     rgb=np.ascontiguousarray(self.raw['vision']['cam_head']['color'])
     proprio=np.ascontiguousarray(np.asarray(current['state'],np.float32))
     return hashlib.sha256(rgb.tobytes()+proprio.tobytes()).hexdigest()
    obs_id=current_id()
    payload={'observation_id':obs_id,'state':state.tolist(),
      'bases':{side:roots[side].tolist() for side in ('left','right')},
      'decision':d,'fingers_m':{'left':.044,'right':.044},
      'held':{'left':False,'right':False},
      'evidence':{'left':'unverified empty gripper, shadow-only assumption',
                  'right':'unverified empty gripper, shadow-only assumption'},
      'horizon':self.horizon,'policy_dt':.04}
    guide=request_plan(payload,port=int(os.environ['MG_AGP_SERVICE_PORT']),timeout=180.,current_observation_id=current_id)
    target_positions=jnp.asarray(validate_reference(guide,arm,self.horizon,.04))
    sample=self._agp_shadow_sampler(arm);base=jnp.asarray(roots[arm])
    zero=sample(rng,observation,noise,jnp.asarray(0.),jnp.asarray(state),base,candidate,target_positions);zero.block_until_ready()
    c_norm=np.asarray(candidate);z=np.asarray(zero)
    zero_physical=decode_policy_actions(self.policy,zero,observation.state)
    zero_exact=bool(c_norm.shape==z.shape and c_norm.dtype==z.dtype and c_norm.tobytes()==z.tobytes()
                    and physical.shape==zero_physical.shape and physical.dtype==zero_physical.dtype and physical.tobytes()==zero_physical.tobytes())
    if os.environ.get('MG_AGP_SERVICE_EXECUTE')=='1':
     from agp_execution_gate import assess as execution_gate
     from pi05_operational_region import validate_region
     from pi05_agp_strength_backtrack import select as select_strength
     validate_region(d.get('position_tolerance_m'),d.get('region_evidence'))
     off=jnp.r_[jnp.asarray(self.jaw_offset),jnp.ones((1,))]
     def execution_jaw_path(a):
      return np.asarray(jax.vmap(lambda q:(jnp.asarray(roots[arm])@link6_in_base(q,self.chain)@off)[:3])(jnp.asarray(a[:,start:start+6])))
     before=execution_jaw_path(c);dist_before=float(np.linalg.norm(before[-1]-target3))
     def evaluate_strength(strength):
      guided=sample(rng,observation,noise,jnp.asarray(strength),jnp.asarray(state),base,candidate,target_positions);guided.block_until_ready()
      projected=merge_selected_arm(candidate,guided,arm=arm,horizon=self.horizon)
      decoded=decode_policy_actions(self.policy,projected,observation.state)[:self.horizon]
      merged=c.copy();merged[:,start:start+6]=decoded[:,start:start+6]
      selected,action_guard=select_action(c,merged,arm=arm,limits=self.limits,max_joint_delta_rad=.05)
      after=execution_jaw_path(selected);max_shift=float(np.max(np.linalg.norm(after-before,axis=-1)))
      dist_after=float(np.linalg.norm(after[-1]-target3))
      gate=execution_gate(state=state,decision=d,grasp_confirmed=bool(self.grasp_gate.confirmed),
        stage_guard=guide['stage_guard'],zero_exact=zero_exact,action_guard=action_guard,
        max_jaw_shift_m=max_shift,before_target_m=dist_before,after_target_m=dist_after)
      diagnostic={'accepted':bool(gate['accepted']),'execution_gate':gate,'action_guard':action_guard,
                  'max_jaw_shift_m':max_shift,'target_distance_before_m':dist_before,'target_distance_after_m':dist_after,
                  'max_normalized_delta':float(np.max(np.abs(np.asarray(projected)-c_norm)))}
      return (selected,np.asarray(projected),diagnostic),diagnostic
     chosen,attempts=select_strength(evaluate_strength)
     shadow={'guidance_strength':attempts[-1]['strength'],'strength_attempts':attempts,
             'trajectory_tolerance_m':AGP_GUIDANCE_RADIUS_M,'observation_id':obs_id,'zero_exact':zero_exact,
             'stage_guard':guide['stage_guard'],'executed':'original candidate',
             'scope':'current agent suggestion and public state; assumed empty grippers; no current scene safety guarantee'}
     shadow.update(attempts[-1])
     if chosen is not None:
      selected,p,_=chosen
      with (self.out/('agp_live_shadow_%04d.npz'%self.chunk)).open('xb') as fh:
       np.savez_compressed(fh,candidate=c_norm,zero=z,candidate_physical_native=physical,zero_physical_native=zero_physical,projected=p,reference_world_m=np.asarray(target_positions))
      shadow['executed']='selected AGP-guided prefix'
      return selected,{'admission':'agp_service_execution_accepted','ground':ground,'decision':decision,'shadow':shadow,**phase_info}
     return c.copy(),{'admission':'agp_service_execution_rejected','ground':ground,'decision':decision,'shadow':shadow,**phase_info}
    guided=sample(rng,observation,noise,jnp.asarray(.05),jnp.asarray(state),base,candidate,target_positions);guided.block_until_ready()
    projected=merge_selected_arm(candidate,guided,arm=arm,horizon=self.horizon);p=np.asarray(projected)
    with (self.out/('agp_live_shadow_%04d.npz'%self.chunk)).open('xb') as fh:
     np.savez_compressed(fh,candidate=c_norm,zero=z,candidate_physical_native=physical,zero_physical_native=zero_physical,projected=p,reference_world_m=np.asarray(target_positions))
    shadow={'guidance_strength':.05,'trajectory_tolerance_m':AGP_GUIDANCE_RADIUS_M,'observation_id':obs_id,'zero_exact':zero_exact,
            'max_normalized_delta':float(np.max(np.abs(p-c_norm))),'stage_guard':guide['stage_guard'],
            'executed':'original candidate','scope':'current agent suggestion and public state; assumed empty grippers; no current scene safety guarantee'}
    return c.copy(),{'admission':'agp_service_shadow_only','ground':ground,'decision':decision,'shadow':shadow,**phase_info}
   except Exception as exc:
    return c.copy(),{'admission':'agp_service_shadow_rejected','ground':ground,'decision':decision,
                     'error':type(exc).__name__+': '+str(exc)[:250],**phase_info}

  from pi05_operational_region import validate_region, region_distance, rotation_drift_rad
  try:
   radius=validate_region(d.get("position_tolerance_m"),d.get("region_evidence"))
  except (TypeError,ValueError):
   return c.copy(),{"admission":"invalid_operational_region","ground":ground,"decision":decision,**phase_info}
  phase_info["operational_region"]={"center_world_m":target3.tolist(),"radius_m":radius,"evidence":d["region_evidence"],"scope":"agent tolerance hypothesis, not measured affordance, reachability or contact proof","orientation_reference":"unexecuted VLA candidate","orientation_limit_rad":.15,"position_cost_scale_m":.01,"weights":{"goal":1.,"orientation":.1,"candidate_joints":.02,"candidate_increments":.01}}
  def position(a):return np.asarray(jax.vmap(lambda q:(jnp.asarray(roots[arm])@link6_in_base(q,self.chain))[:3,3])(jnp.asarray(a[:,start:start+6])))
  def jaw_position(a):
   off=jnp.r_[jnp.asarray(self.jaw_offset),jnp.ones((1,))]
   return np.asarray(jax.vmap(lambda q:(jnp.asarray(roots[arm])@link6_in_base(q,self.chain)@off)[:3])(jnp.asarray(a[:,start:start+6])))
  before=position(c);jaw_before=jaw_position(c)
  def rotations(a):return np.asarray(jax.vmap(lambda q:(jnp.asarray(roots[arm])@link6_in_base(q,self.chain))[:3,:3])(jnp.asarray(a[:,start:start+6])))
  reference_rotations=rotations(c)
  before_region=float(region_distance(jnp.asarray(jaw_before[-1]),jnp.asarray(target3),radius))
  if before_region<=1e-6:
   return c.copy(),{"admission":"candidate_satisfies_region","ground":ground,"decision":decision,**phase_info}
  def evaluate(strength):
   guided=self._sampler(arm)(rng,observation,noise,jnp.asarray(strength),jnp.asarray(state),jnp.asarray(roots[arm]),jnp.asarray(target3),jnp.asarray(cv),jnp.asarray(k),jnp.asarray(target),candidate,jnp.asarray(radius));guided.block_until_ready()
   trial=decode_policy_actions(self.policy,guided,observation.state)[:self.horizon];merged=c.copy();merged[:,start:start+6]=trial[:,start:start+6]
   selected,guard=select_action(c,merged,arm=arm,limits=self.limits,max_joint_delta_rad=.05)
   after=position(selected);shift=float(np.max(np.linalg.norm(after-before,axis=-1)));jaw_after=jaw_position(selected);p,z=project_path(jnp.asarray(jaw_after),cv,k);p=np.asarray(p);z=np.asarray(z)
   improvement=float(np.linalg.norm(xy[arm][-1]-target)-np.linalg.norm(p[-1]-target));jaw_shift=float(np.max(np.linalg.norm(jaw_after-jaw_before,axis=-1)));depth_improvement=float(np.linalg.norm(jaw_before[-1]-target3)-np.linalg.norm(jaw_after[-1]-target3));admit=bool(guard['accepted'] and shift<=.01 and jaw_shift<=.01 and np.isfinite(p).all() and np.all(z>1e-4) and improvement>0 and depth_improvement>0)
   orientation_drift=float(np.max(rotation_drift_rad(rotations(selected),reference_rotations)))
   after_region=float(region_distance(jnp.asarray(jaw_after[-1]),jnp.asarray(target3),radius))
   admit=bool(admit and np.isfinite(orientation_drift) and orientation_drift<=.15 and after_region<before_region)
   return selected,{'region_error_before_m':before_region,'region_error_after_m':after_region,'max_orientation_drift_rad':orientation_drift,'strength':strength,'accepted':admit,'guard':guard,'link6_max_shift_m':shift,'jaw_midpoint_max_shift_m':jaw_shift,'pixel_improvement':improvement,'jaw_distance_improvement_m':depth_improvement}
  selected,attempts=backtrack(d['strength'],evaluate)
  extra={'admission':'accepted' if selected is not None else 'guard_rejected','ground':ground,'decision':decision,'backtrack_attempts':attempts,'depth_sensor':sensor,'jaw_midpoint_offset_m':self.jaw_offset.tolist(),'jaw_scope':'AGP-style grasp-center TCP from public gripper_bias; fingertips and contact unverified','target_depth_verified':False,'contact_verified':False,**phase_info}
  return (selected if selected is not None else c.copy()),extra
