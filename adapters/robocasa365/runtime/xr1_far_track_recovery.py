"""Reacquire a distant tracked surface after repeated closed-gripper observations.

This detects a conflict between two public geometric hypotheses; it does not
infer a grasp, object identity, failure, causality, or collision.
"""
import math

class FarTrackRecovery:
    def __init__(self):self.count=0;self.last_step=None
    def observe(self,follow,closed,step):
        if type(step) is not int or step<0:raise ValueError('invalid observation step')
        if self.last_step is not None and step<=self.last_step:
            return {'reacquire':False,'reason':'duplicate_or_stale_observation','count':self.count}
        self.last_step=step
        try:distance=float(follow['surface_hand_m'])
        except (TypeError,ValueError,KeyError,OverflowError):distance=float('nan')
        eligible=isinstance(follow,dict) and follow.get('status')=='tracked' and closed is True and math.isfinite(distance) and distance>.20
        self.count=self.count+1 if eligible else 0
        if self.count>=2:
            self.count=0
            return {'reacquire':True,'reason':'two_closed_observations_far_from_tracked_surface','count':0,
                    'scope':'unverified public geometry conflict; not grasp or identity evidence'}
        return {'reacquire':False,'reason':'tracking' if eligible else 'not_eligible','count':self.count}
