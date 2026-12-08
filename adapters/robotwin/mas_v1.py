"""Provisional 3D candidate generation/scoring, not robot motion control."""
import numpy as np

def _target(memory, obj_id, min_confidence, max_age):
    if not np.isfinite(min_confidence) or not np.isfinite(max_age) or not 0 <= min_confidence <= 1 or max_age < 0: raise ValueError('invalid freshness/confidence limits')
    matches=memory.query(id=obj_id)
    if len(matches)!=1: raise ValueError('unknown object')
    obj=matches[0]
    confidence=obj.get('confidence'); seen=obj.get('last_seen_step'); now=memory.step
    if confidence is None or seen is None or not np.isfinite([confidence,seen,now]).all() or seen>now or confidence<min_confidence or confidence>1 or now-seen>max_age:
        raise ValueError('object observation too uncertain or stale')
    p=np.asarray(obj['center'],dtype=float)
    if p.shape!=(3,) or not np.isfinite(p).all(): raise ValueError('invalid target center')
    return obj,p

def pregrasp_pose(memory,obj_id,approach,*,min_confidence,max_age):
    """Return base-frame candidate from a frozen dev template; caller must plan and collision-check."""
    _,center=_target(memory,obj_id,min_confidence,max_age)
    if not isinstance(approach,dict) or not approach.get('dev_source') or approach.get('dev_success_count',0)<1:
        raise ValueError('a successful-dev-derived approach template and provenance are required')
    offset=np.asarray(approach['offset_base_m'],dtype=float); quat=np.asarray(approach['orientation_xyzw_base'],dtype=float)
    if offset.shape!=(3,) or not np.isfinite(offset).all() or not .08<=np.linalg.norm(offset)<=.15: raise ValueError('pregrasp offset must be 8–15 cm')
    if quat.shape!=(4,) or not np.isfinite(quat).all() or abs(np.linalg.norm(quat)-1)>1e-3: raise ValueError('orientation must be a normalized xyzw quaternion')
    return {'position_base_m':(center+offset).tolist(),'orientation_xyzw_base':quat.tolist(),'target_id':str(obj_id),'dev_source':approach['dev_source'],'requires_ik_and_collision_check':True}

def score_chunk(memory,chunk,obj_id,*,decode,check_collision,check_gripper,min_confidence,max_age):
    """Score only after caller checks complete robot trajectory and gripper semantics.

    decode(chunk) returns {'ee_positions_base_m': Tx3, ...}; the checker sees the
    entire decoded trajectory, including robot joint states, obstacles and timing.
    Checkers must return literal True only after validating; False/None abstains.
    """
    _,center=_target(memory,obj_id,min_confidence,max_age)
    if not all(callable(f) for f in (decode,check_collision,check_gripper)):raise ValueError('decoder and both safety checks required')
    decoded=decode(chunk)
    path=np.asarray(decoded['ee_positions_base_m'],dtype=float)
    if path.ndim!=2 or path.shape[1]!=3 or not len(path) or not np.isfinite(path).all():raise ValueError('decoder must provide finite base-frame EE path')
    if check_collision(decoded,memory.snapshot()) is not True: return {'eligible':False,'reason':'collision_or_unknown'}
    if check_gripper(decoded) is not True: return {'eligible':False,'reason':'gripper_invalid_or_unknown'}
    distance=float(np.linalg.norm(path[-1]-center))
    return {'eligible':True,'score':-distance,'endpoint_distance_m':distance,'target_id':str(obj_id),'note':'score is geometric only; safety depends on caller checkers'}
