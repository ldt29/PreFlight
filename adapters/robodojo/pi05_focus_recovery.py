"""Bounded re-planning trigger after repeated focus-observation failures."""
import numpy as np
class FocusRecovery:
    def __init__(self, limit=3):
        self.limit=limit; self.role=None; self.misses=0
    def update(self, role, missing, *, confirmed_grasp, grippers):
        if role!=self.role:self.role=role;self.misses=0
        if not missing:
            self.misses=0
            return {"replan":False,"misses":0,"reason":"observed"}
        self.misses+=1
        g=np.asarray(grippers,dtype=float)
        clear=(g.shape==(2,) and np.isfinite(g).all() and bool(np.all(g>.8)))
        replan=bool(self.misses>=self.limit and confirmed_grasp is False and clear)
        result={"replan":replan,"misses":self.misses,"reason":"reobserve_roles" if replan else "wait_for_observation","scope":"commanded gripper values are not evidence of grasp or absence"}
        if replan:self.misses=0
        return result
