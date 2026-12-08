"""Read-only public robot-pose trace; never supplies a target or model input.

RoboDojo get_real_endpose returns link6 position relative to env origin, with
world orientation. Adding the explicitly supplied public env origin and then
the registered link6 TCP offset gives a simulator SDK robot-pose diagnostic.
It is not object state, contact, grasp, safety or a causal effect measurement.
"""
import numpy as np


def sdk_trace(raw,offset):
    origin=np.asarray(raw['memguide_calibration']['env_origin_world_m'],dtype=float)
    offset=np.asarray(offset,dtype=float)
    if origin.shape!=(3,)or offset.shape!=(3,)or not np.isfinite(origin).all()or not np.isfinite(offset).all():
        raise ValueError('explicit finite public frame origin and TCP offset required')
    arms={}
    for arm in ('left','right'):
        pose=np.asarray(raw['state'][arm+'_ee_pose'],dtype=float)
        if pose.shape!=(7,)or not np.isfinite(pose).all()or not np.isclose(np.linalg.norm(pose[3:]),1.,atol=1e-4,rtol=0):
            raise ValueError('finite public SDK link6 pose with WXYZ unit quaternion required')
        w,x,y,z=pose[3:]/np.linalg.norm(pose[3:])
        rotation=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
                           [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
                           [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
        tcp=pose[:3]+origin+rotation@offset
        arms[arm]={'link6_env_position_world_orientation_wxyz':pose.tolist(),'sdk_tcp_world_m':tcp.tolist()}
    return {'frame':'RoboDojo public world: env-relative SDK link6 position + public env origin; world WXYZ orientation',
            'env_origin_world_m':origin.tolist(),'tcp_offset_link6_m':offset.tolist(),'arms':arms,
            'scope':__doc__}
