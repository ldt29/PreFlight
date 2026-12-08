"""Explicit RGB-D keypoint -> existing native G1 endpoint cost.

No grounding, simulator handle, task branch, learned model or new flow update.
Strength is fixed by the registered calibration; guards fall back, never retune.
"""
import copy,hashlib,math
import numpy as np
import torch
from guide_conditioning import Condition,cost
from xr1_ee_decoder import decode_ee_path
PROFILE='v3_basis_g1_point_fixed_v1'
GAIN=.22019056029085984
GOAL_WEIGHT=4.
BOUND=.1
C0=.6

def action_ref(action):
 a=np.ascontiguousarray(action,dtype=np.float32)
 if a.shape!=(16,12) or not np.isfinite(a).all():raise ValueError('invalid native candidate')
 return hashlib.sha256(a.tobytes()).hexdigest()

def infer(guided,inputs,seed,native,context,current_observation_id):
 strength=float(context['strength'])
 if not math.isfinite(strength) or not 0<=strength<=20:raise ValueError('point strength range')
 detail={'point_tool_profile':PROFILE,'mode':'G1','family':'cost_guidance','requested_strength':strength,'fixed_schedule':'native5step_constant','execution_horizon':16,'goal_weight':GOAL_WEIGHT,'bound_normalized':BOUND,'c0':C0}
 if strength==0:return native,dict(detail,active=False,reason='native_zero_bypass',applied_strength=0.)
 if context.get('observation_id')!=current_observation_id or not current_observation_id:raise ValueError('point observation reference mismatch')
 a=native.actions.detach().float()
 if a.ndim!=3 or a.shape[:2]!=(1,16) or a.shape[-1]<12:raise ValueError('point native action shape')
 original=a[0,:,:12].cpu().numpy()
 if context.get('candidate_ref')!=action_ref(original):raise ValueError('point candidate reference mismatch')
 target=np.asarray(context['target_base_m'],dtype=float);start=inputs['state'][...,-1,:3].detach().float()
 if target.shape!=(3,) or not np.isfinite(target).all() or start.shape!=(1,3):raise ValueError('point geometry/frame')
 if context.get('frame')!='base' or context.get('phase')!='approach' or not isinstance(context.get('target_ref'),str) or not context['target_ref']:raise ValueError('point provenance/phase')
 confidence=float(context['confidence'])
 if not math.isfinite(confidence) or not 0<=confidence<=1:raise ValueError('point confidence')
 if confidence<=C0:return native,dict(detail,active=False,reason='point_confidence_gate',applied_strength=0.)
 def path(clean):return decode_ee_path(clean,start,0.,1.,GAIN)
 condition=Condition(target=torch.as_tensor(target,dtype=torch.float32,device=a.device),path=path,goal_weight=GOAL_WEIGHT)
 sampled=guided.infer(inputs,int(seed),condition,mode='G1',strength=strength,confidence=confidence,c0=C0)
 selected=sampled.actions.detach().clone();selected[...,0,:]=native.actions[...,0,:];selected[...,3:]=native.actions[...,3:]
 delta=(selected.float()-a).abs();finite=bool(torch.isfinite(selected).all());maximum=float(delta.max()) if finite else None
 before=float(cost(a,condition));after=float(cost(selected.float(),condition)) if finite else None
 nominal=path(selected.float())-path(a);maxshift=float(torch.linalg.vector_norm(nominal,dim=-1).max()) if finite else None
 valid=finite and maximum<=BOUND and math.isfinite(before) and math.isfinite(after) and after<before
 out=copy.copy(sampled);out.actions=selected if valid else native.actions
 return out,dict(detail,active=bool(valid),reason='active' if valid else 'point_bound_or_cost_reject',applied_strength=strength*(confidence-C0)/(1-C0) if valid else 0.,confidence=confidence,candidate_ref=context['candidate_ref'],target_base_m=target.tolist(),target_ref=context['target_ref'],frame='base',phase='approach',max_action_delta=maximum,nominal_cost_before=before,nominal_cost_after=after,nominal_max_path_shift_m=maxshift,first_action_native_exact=True,unaffected_dimensions_native_exact=True,scope='Nominal endpoint cost and bounded command change only; no physical/contact/IK/collision guarantee')
