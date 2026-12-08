"""Public-state native-candidate approach screening and command admission."""
import numpy as np
from scipy.spatial.transform import Rotation

def tcp(row, arm):
    i = 0 if arm == 'left' else 8
    q = np.asarray(row[i+3:i+7], dtype=float)
    if not np.isfinite(q).all() or np.linalg.norm(q) < 1e-6:
        raise ValueError('invalid quaternion')
    return np.asarray(row[i:i+3], dtype=float) + Rotation.from_quat(q[[1,2,3,0]]).apply([.12,0,0])

def plan(reference, state, target):
    reference = np.asarray(reference); state = np.asarray(state); target = np.asarray(target)
    if reference.ndim != 2 or reference.shape[1] != 16 or state.shape != (16,) or target.shape != (3,):
        raise ValueError('invalid input shape')
    if not all(np.isfinite(x).all() for x in (reference,state,target)):
        raise ValueError('nonfinite input')
    ends = {arm: tcp(reference[-1],arm) for arm in ('left','right')}
    arm = min(ends, key=lambda a: np.linalg.norm(ends[a]-target))
    i = 0 if arm == 'left' else 8
    closing = np.flatnonzero(reference[:, i+7] < .8)
    prefix = int(closing[0]) if len(closing) else len(reference)
    start_dist = float(np.linalg.norm(tcp(state,arm)-target))
    end_dist = float(np.linalg.norm(tcp(reference[prefix-1],arm)-target)) if prefix else start_dist
    details = {'arm':arm,'start_distance_m':start_dist,'native_endpoint_distance_m':end_dist,
               'measured_gripper':float(state[i+7]),'native_min_gripper':float(reference[:,i+7].min()), 'prefix_length':prefix}
    if state[i+7] < .8 or prefix == 0:
        return None, dict(details, reason='no_open_prefix')
    if start_dist-end_dist < .02:
        return None, dict(details, reason='native_not_approaching')
    if end_dist < .01:
        return None, dict(details, reason='already_near_target')
    endpoint = tcp(reference[prefix-1],arm)
    delta = target-endpoint
    waypoint = endpoint + delta * (min(.03, end_dist)/end_dist)
    return waypoint, dict(details, reason='eligible',requested_endpoint_shift_m=float(np.linalg.norm(waypoint-ends[arm])))

def admit(reference, candidate):
    r=np.asarray(reference); c=np.asarray(candidate)
    if r.shape != c.shape or r.ndim != 2 or r.shape[1] != 16 or not np.isfinite(c).all():
        return False, {'reason':'invalid_candidate'}
    d=c-r
    armmax=max(float(np.linalg.norm(d[:,0:3],axis=1).max()),float(np.linalg.norm(d[:,8:11],axis=1).max()))
    first=max(float(np.linalg.norm(d[0,0:3])),float(np.linalg.norm(d[0,8:11])))
    grip=float(np.max(np.abs(d[:,[7,15]])))
    quat=float(np.max(np.abs(d[:,[3,4,5,6,11,12,13,14]])))
    details={'max_arm_xyz_delta_m':armmax,'first_arm_xyz_delta_m':first,'max_gripper_delta':grip,'max_quaternion_component_delta':quat}
    if armmax>.04 or first>.01 or grip>.05 or quat>.05:
        return False, dict(details,reason='candidate_outside_trust_region')
    return True, dict(details,reason='accepted')


def merge_prefix(reference, candidate, arm, prefix):
    """Admit only selected-arm XYZ before native closure; copy everything else."""
    r=np.asarray(reference); c=np.asarray(candidate)
    if r.shape != c.shape or r.ndim != 2 or r.shape[1] != 16 or not np.isfinite(c).all():
        raise ValueError('invalid candidate')
    if arm not in ('left','right') or not 0 < prefix <= len(r):
        raise ValueError('invalid prefix')
    out=r.copy(); i=0 if arm == 'left' else 8
    out[:prefix,i:i+3]=c[:prefix,i:i+3]
    return out

def prefix_compatible(reference, candidate, arm, prefix):
    r=np.asarray(reference); c=np.asarray(candidate)
    if r.shape != c.shape or r.ndim != 2 or r.shape[1] != 16 or arm not in ('left','right') or not 0 < prefix <= len(r): return False
    permitted=np.zeros(r.shape,dtype=bool); i=0 if arm == 'left' else 8
    permitted[:prefix,i:i+3]=True
    return bool(np.array_equal(r[~permitted],c[~permitted]))


def merge_prefix_smoothed(reference, candidate, arm, prefix):
    """Spread selected XYZ correction locally, fading at protected boundaries."""
    r=np.asarray(reference); c=np.asarray(candidate)
    # Reuse all shape, finite, arm and prefix validation.
    merge_prefix(r,c,arm,prefix)
    i=0 if arm == 'left' else 8
    delta=c[:prefix,i:i+3]-r[:prefix,i:i+3]
    kernel=np.array([1.,2.,3.,2.,1.],dtype=float)/9.
    smoothed=np.stack([np.convolve(delta[:,j],kernel,mode='full')[2:2+prefix] for j in range(3)],axis=1)
    out=r.copy();out[:prefix,i:i+3]=r[:prefix,i:i+3]+smoothed
    return out
