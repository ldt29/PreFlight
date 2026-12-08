"""Single-snapshot AGP planner bridge; does not interact with a simulator.

The caller must pause the simulator, preserve observation identity through the
call, provide evidence-backed held state, and separately validate the resulting
policy action. Static planner scene != full current-scene collision safety.
"""
import time
from types import SimpleNamespace
import numpy as np
from agp_live_contract import PublicRequest,native_actions
from agp_plan_bridge import Observation,prepare_guide
from agp_stage_guard import make_stage_guard


class LivePlanner:
    def __init__(self, root, tcp_transforms, *, dt=.04):
        from migration.worker import Worker
        from agp_core.policy_planner import PolicyPlanner,public_arm_bases
        from agp_core.public_camera import default_model
        self.root=root;self.tcp={};self.dt=float(dt)
        if not np.isfinite(self.dt) or self.dt<=0:raise ValueError('invalid dt')
        for arm in ('left','right'):
            t=np.asarray(tcp_transforms[arm],float)
            if t.shape!=(4,4) or not np.isfinite(t).all():raise ValueError('invalid tcp calibration')
            self.tcp[arm]=t
        self.model=default_model(str(root))
        self.planner=PolicyPlanner.from_public_config('x5',root_pose=public_arm_bases(root=root)[0],task='stack_bowls',root=root,interpolation_dt=self.dt)
        self.worker=Worker.__new__(Worker);self.worker.dt=self.dt
        self.worker.rm=SimpleNamespace(planner={'x5':self.planner})

    def plan(self, req, *, horizon, policy_dt, current_observation_id, simulator_fingerprint, max_age_s=120.):
        from migration.worker import pose
        from agp_core.arm_guard import ArmGuardGeometry,ArmKinematics
        if not isinstance(req,PublicRequest):raise ValueError('validated public request required')
        if not callable(current_observation_id) or not callable(simulator_fingerprint):raise ValueError('identity and fingerprint hooks required')
        if current_observation_id()!=req.observation_id:raise ValueError('stale observation')
        # AGP's public tabletop model is static; reject large calibration changes.
        for arm in ('left','right'):
            if np.max(np.abs(req.bases[arm]-self.model.T_world_base[arm])) > .002:
                raise ValueError('robot base incompatible with static public planner scene')
        self.worker.arms={};starts={}
        for arm,offset in (('left',0),('right',7)):
            q=req.state[offset:offset+6].copy();base=req.bases[arm]
            robot=SimpleNamespace(robot_name='x5',entity_origin_pose=pose(base))
            self.worker.arms[arm]={'robot':robot,'base':base,'tcp':self.tcp[arm],'initial':q.copy()}
            starts[arm]={'joints':q,'tcp':self.worker._predicted_tcp(arm,q),'transit_velocity':2.5}
        geometry=ArmGuardGeometry(req.bases,kinematics=ArmKinematics(self.model))
        guard=make_stage_guard(geometry,req.fingers_m,req.held)
        obs=Observation(req.observation_id,time.monotonic(),starts,req.bases)
        return prepare_guide(self.worker,obs,native_actions(req),horizon=horizon,policy_dt=policy_dt,
                             current_observation_id=current_observation_id,simulator_fingerprint=simulator_fingerprint,
                             planner_public_scene_verified=True,stage_guard=guard,max_age_s=max_age_s)
