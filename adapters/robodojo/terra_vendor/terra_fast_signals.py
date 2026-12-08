"""Observation-only fast signals for GUIDE's TerraBellRuntime.

Tracking failure returns no tracking update, not a pause: the runtime retains
and decays the prior anchor. Optical-flow continuity is not a semantic identity
or metric-depth validation. This component never calls a detector or simulator.
"""
import math,time
import numpy as np
from head_fast_path import HeadFastPath


def _p(value,n):
    x=np.asarray(value,dtype=float)
    if x.shape!=(n,) or not np.isfinite(x).all():raise ValueError('invalid position')
    return x


class TerraFastSignals:
    def __init__(self,tracker=None):self.tracker=tracker or HeadFastPath();self.target_id=None
    def reset(self):self.tracker.reset();self.target_id=None
    def prime(self,*,rgb,mask,K,E,point_world_m,object_id,anchor_identity_confirmed):
        if anchor_identity_confirmed is not True:raise ValueError('caller-confirmed anchor identity required')
        start=time.perf_counter();self.tracker.prime(rgb=rgb,mask=mask,K=K,E=E,point_world_m=point_world_m,target_id=str(object_id));self.target_id=str(object_id)
        return {'status':'primed','latency_s':time.perf_counter()-start,'identity_basis':'continuity from caller-confirmed anchor, not independently verified'}
    def update(self,*,rgb,K,E,object_id,chunk,static_scene):
        start=time.monotonic()
        if self.target_id is None or str(object_id)!=self.target_id:
            return {'tracking_observation':None,'tracking_status':'unavailable','tracking_reason':'no matching confirmed anchor','latency_s':time.monotonic()-start}
        try:
            result=self.tracker.update(rgb=rgb,K=K,E=E,target_id=str(object_id),frame_id=chunk,static_scene=static_scene,started_at=start)
            if result.get('status')=='current':
                return {'tracking_observation':{'object_id':str(object_id),'point_world_m':result['point_world_m'],'identity_confirmed':True},'tracking_status':'observed_flow_consistent','tracking_reason':None,'tracked_features':result.get('tracked_features'),'latency_s':time.monotonic()-start,'identity_basis':'flow continuity only; not independent semantic identity'}
            return {'tracking_observation':None,'tracking_status':'unavailable','tracking_reason':result.get('pause_reason'),'latency_s':time.monotonic()-start}
        except (ValueError,TypeError,KeyError) as exc:
            self.tracker.reset();return {'tracking_observation':None,'tracking_status':'invalid_input','tracking_reason':str(exc),'latency_s':time.monotonic()-start}


def point_validator(*,extrinsics_cv,robot_spheres=()):
    """Build GUIDE validator from world-to-camera E and observed robot spheres.

    Behind all cameras or within any supplied sphere is invalid. Cameras need
    positive depth only; off-screen alone does not invalidate an anchor. Sphere
    coverage is only as complete as supplied by the caller.
    """
    cameras=[np.asarray(x,float) for x in extrinsics_cv]
    if not cameras or any(E.shape!=(3,4) or not np.isfinite(E).all() for E in cameras):raise ValueError('invalid cameras')
    spheres=[]
    for s in robot_spheres:
        center=_p(s['center_world_m'],3);radius=float(s['radius_m'])
        if not math.isfinite(radius) or radius<=0:raise ValueError('invalid robot sphere')
        spheres.append((center,radius))
    def validate(point):
        try:p=_p(point,3)
        except (ValueError,TypeError):return 'invalid_point'
        if any(np.linalg.norm(p-center)<=radius for center,radius in spheres):return 'inside_robot_body'
        if not any((E[:,:3]@p+E[:,3])[2]>0 for E in cameras):return 'behind_cameras'
        return True
    return validate


def gripper_signal(*,object_id,ee_position,ee_rotation,closed,grasp_confirmed):
    """Adapt measured proprio and caller's confirmed grasp event to runtime."""
    if not isinstance(closed,bool) or not isinstance(grasp_confirmed,bool):raise ValueError('boolean events required')
    p=_p(ee_position,3);R=np.asarray(ee_rotation,float)
    if R.shape!=(3,3) or not np.isfinite(R).all() or not np.allclose(R.T@R,np.eye(3),atol=1e-4) or np.linalg.det(R)<.999:raise ValueError('invalid EE rotation')
    return {'object_id':str(object_id),'ee_position':p.tolist(),'ee_rotation':R.tolist(),'closed':closed,'grasp_confirmed':grasp_confirmed}
