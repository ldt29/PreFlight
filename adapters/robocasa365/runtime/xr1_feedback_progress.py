"""Descriptive observed EE progress towards prior guided target; no causal claim."""
import json
import numpy as np
from scipy.spatial.transform import Rotation

def assess(records):
 if not records:return {'status':'no_previous_block'}
 r=records[-1];g=r.get('guide') or {}
 if not g.get('active'):return {'status':'previous_block_unguided'}
 try:
  c=json.loads(r['next_observation']['consequence']);t=np.asarray(g['target'],float)
  b0=np.asarray(c['base_before'],float);b1=np.asarray(c['base_after'],float)
  e0=np.asarray(c['ee_base_before'],float);e1=np.asarray(c['ee_base_after'],float)
  q0=np.asarray(c['base_quat_before'],float);q1=np.asarray(c['base_quat_after'],float)
  if any(v.shape!=(3,) or not np.isfinite(v).all() for v in (t,b0,b1,e0,e1)):raise ValueError('invalid vector')
  if any(v.shape!=(4,) or not np.isfinite(v).all() or np.linalg.norm(v)<1e-8 for v in (q0,q1)):raise ValueError('invalid quaternion')
  a=Rotation.from_quat(q0);b=Rotation.from_quat(q1);target=b0+a.apply(t);hand0=b0+a.apply(e0);hand1=b1+b.apply(e1)
  before=float(np.linalg.norm(target-hand0));after=float(np.linalg.norm(target-hand1));change=after-before
  return {'status':'observed','previous_step':r['step'],'before_m':before,'after_m':after,'distance_change_m':change,'replan':bool(change>.01),'scope':'fixed previous target hypothesis; observed motion, not causal and object may move'}
 except (ValueError,TypeError,KeyError,IndexError,json.JSONDecodeError):return {'status':'invalid_or_incomplete_feedback'}
