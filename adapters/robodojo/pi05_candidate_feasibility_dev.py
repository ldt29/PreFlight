"""Conservative public-geometry candidate selection; never authorizes action."""
import numpy as np


def stalled_arm(state, current, point, *, phase, identity_current, receipt_current, native_paths=None):
    s=np.asarray(state,float); c=np.asarray(current,float); p=np.asarray(point,float)
    if s.shape!=(14,) or c.shape!=(2,3) or p.shape!=(3,) or not all(np.isfinite(x).all() for x in (s,c,p)):
        return None, {'reason':'invalid_public_geometry'}
    if phase!='approach' or identity_current is not True or receipt_current is not True:
        return None, {'reason':'current_semantic_evidence_unavailable'}
    if np.min(s[[6,13]])<.9:
        return None, {'reason':'public_grippers_not_open'}
    distances=np.linalg.norm(c-p,axis=1);i=int(np.argmin(distances));near=float(distances[i]);far=float(distances[1-i])
    if not (.032 < near <= .15):
        return None, {'reason':'ambiguous_or_outside_local_reach','distances_m':distances.tolist()}
    evidence='separated_distances';motion=None
    if far-near < .20:
        path=np.asarray(native_paths,float) if native_paths is not None else np.empty((0,2,3))
        if path.ndim!=3 or path.shape[1:]!=(2,3) or not len(path) or not np.isfinite(path).all():
            return None, {'reason':'ambiguous_or_outside_local_reach','distances_m':distances.tolist()}
        motion=np.max(np.linalg.norm(path-c[None,:,:],axis=2),axis=0)
        if not (motion[i]>=.03 and motion[1-i]<=.005):
            return None, {'reason':'ambiguous_or_outside_local_reach','distances_m':distances.tolist(),'native_motion_m':motion.tolist()}
        evidence='unique_near_and_uniquely_native_active_arm'
    return ('left','right')[i], {'reason':'unique_near_public_candidate_only','distances_m':distances.tolist(),
        'selection_evidence':evidence,'native_motion_m':None if motion is None else motion.tolist(),
        'scope':'Candidate evaluation only; planner, latch, current identity, bounds and FK verifier remain mandatory.'}


def no_vertical_deterioration(native, guided, target, arm):
    c=np.asarray(native,float);g=np.asarray(guided,float);p=np.asarray(target,float)
    if c.shape!=g.shape or c.ndim!=3 or c.shape[1:]!=(2,3) or not len(c) or p.shape!=(3,) or arm not in ('left','right') or not all(np.isfinite(x).all() for x in (c,g,p)):
        return False, {'reason':'invalid_fk'}
    side=0 if arm=='left' else 1
    # No executed-prefix vertical target-error deterioration beyond numerical epsilon.
    deterioration=np.abs(g[:,side,2]-p[2])-np.abs(c[:,side,2]-p[2])
    maximum=float(np.max(deterioration));return maximum<=1e-9, {'maximum_vertical_error_deterioration_m':maximum,'limit_m':1e-9}
