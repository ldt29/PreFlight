"""Development-only admission for selected AGP-guided Pi05 actions.

This checks nominal geometry and observed gripper state. It does not validate
contact, object identity, scene collision, or physical-robot safety.
"""
import math
import numpy as np


def assess(*,state,decision,grasp_confirmed,stage_guard,zero_exact,action_guard,
           max_jaw_shift_m,before_target_m,after_target_m):
    q=np.asarray(state,dtype=float)
    if q.shape!=(14,) or not np.isfinite(q).all():return {'accepted':False,'reason':'invalid_state'}
    # Restrict the initial live experiment to open grippers and unconfirmed
    # pregrasp: no claim that an open command proves a gripper is empty.
    if q[6]<.9 or q[13]<.9 or grasp_confirmed is not False:
        return {'accepted':False,'reason':'not_open_unconfirmed_pregrasp'}
    if not isinstance(decision,dict) or decision.get('intervene') is not True or decision.get('phase') not in ('approach','grasp'):
        return {'accepted':False,'reason':'not_approved_approach'}
    if not isinstance(stage_guard,dict) or stage_guard.get('ok') is not True or zero_exact is not True:
        return {'accepted':False,'reason':'planning_or_zero_check_failed'}
    if not isinstance(action_guard,dict) or action_guard.get('accepted') is not True:
        return {'accepted':False,'reason':'joint_guard_rejected'}
    numbers=(max_jaw_shift_m,before_target_m,after_target_m)
    if any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) or x<0 for x in numbers):
        return {'accepted':False,'reason':'invalid_geometry'}
    if max_jaw_shift_m>.01:return {'accepted':False,'reason':'jaw_displacement_too_large'}
    if before_target_m-after_target_m<.0001:return {'accepted':False,'reason':'no_nominal_target_improvement'}
    return {'accepted':True,'reason':'bounded_nominal_approach',
            'scope':'simulation development, no contact, object identity or collision guarantee'}
