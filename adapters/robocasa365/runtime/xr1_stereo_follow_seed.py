"""Seed a visual track only when stereo and same-frame depth agree.

Geometry is a hypothesis; agreement does not establish object identity or grasp.
"""
import numpy as np
from xr1_single_view_depth import surface_from_depth


def seed_if_consistent(tracker, stereo_xyz, points, observations, camera_keys, clip, base, quat, ee, step, confidence, commanded_closed, max_gap_m=.04):
    result={'status':'unavailable','reason':'no_eligible_stereo_observation','scope':'same-frame depth and stereo consistency, not identity, contact or grasp proof'}
    if tracker is None or tracker.state is not None or clip is None or commanded_closed or not isinstance(confidence,(int,float)) or isinstance(confidence,bool) or not np.isfinite(confidence) or confidence<.6:
        return result
    try:
        xyz=np.asarray(stereo_xyz,dtype=float)
        if xyz.shape!=(3,) or not np.isfinite(xyz).all() or not np.isfinite(max_gap_m) or max_gap_m<=0: return result
        for side in ('left','right'):
            try:
                uv=points.get(side); key=camera_keys[side]
                geo=surface_from_depth(side,uv,observations[key+'_depth'],*clip)
                distance=float(np.linalg.norm(np.asarray(geo['xyz_base'])-xyz))
                if not np.isfinite(distance) or distance>max_gap_m:continue
                if tracker.seed(side,uv,observations[key],observations[key+'_depth'],base,quat,ee,step):
                    return {'status':'seeded','camera':side,'gap_m':distance,'scope':result['scope']}
            except (KeyError,TypeError,ValueError):continue
    except (TypeError,ValueError,KeyError):pass
    result['reason']='depth_invalid_or_disagrees';return result
