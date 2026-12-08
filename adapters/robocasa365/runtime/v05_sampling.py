"""Seeded XR1 chunk selection with explicit no-target medoid fallback."""
import hashlib
import numpy as np

def candidate_seeds(base,n):
    if type(n) is not int or n<1 or n>8:raise ValueError('invalid candidate count')
    seeds=[int(base)]
    for i in range(1,n):
        seeds.append(int.from_bytes(hashlib.sha256(f'mas-v05-sample:{base}:{i}'.encode()).digest()[:8],'big') & ((1<<63)-1))
    if len(set(seeds))!=n:raise ValueError('candidate seed collision')
    return seeds

def medoid_index(chunks):
    a=np.stack([np.asarray(c,dtype=float).reshape(-1) for c in chunks])
    if not np.isfinite(a).all():raise ValueError('non-finite actions')
    return int(np.argmin(np.linalg.norm(a[:,None]-a[None,:],axis=-1).sum(axis=1)))

def score_path(path,target,obstacles=(),gripper=None):
    """Score an observation-derived predicted EE path, target and AABBs."""
    path=np.asarray(path,dtype=float);target=np.asarray(target,dtype=float)
    if path.ndim!=2 or path.shape[1]!=3 or len(path)==0 or target.shape!=(3,) or not np.isfinite(path).all() or not np.isfinite(target).all():raise ValueError('invalid geometry')
    collision=0
    for box in obstacles:
        lo=np.asarray(box['min'],dtype=float);hi=np.asarray(box['max'],dtype=float)
        if lo.shape!=(3,) or hi.shape!=(3,) or not np.isfinite(lo).all() or not np.isfinite(hi).all() or (lo>hi).any():raise ValueError('invalid obstacle box')
        collision+=int(np.any(np.all((path>=lo)&(path<=hi),axis=1)))
    changes=0 if gripper is None else int(np.count_nonzero(np.diff(np.asarray(gripper,dtype=float)>=.5)))
    return float(np.linalg.norm(path[-1]-target)+collision+0.01*max(0,changes-1))

def select(chunks,scorer=None):
    medoid=medoid_index(chunks)
    if scorer is None:return medoid,{'method':'medoid','scores':None}
    scores=[scorer(c) for c in chunks]
    if all(x is None for x in scores):return medoid,{'method':'medoid_no_valid_target','scores':None}
    if any(x is None or not np.isfinite(x) for x in scores):raise ValueError('partial or invalid geometry scores')
    return int(np.argmin(scores)),{'method':'observation_3d','scores':[float(x) for x in scores]}
