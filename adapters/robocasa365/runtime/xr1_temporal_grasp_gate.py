"""Experimental multi-observation co-motion evidence, not physical contact truth."""
import numpy as np

class TemporalGraspGate:
    def __init__(self):self.reset()
    def reset(self):self.previous=None;self.streak=0
    def update(self,track,review,step):
        result={'confirmed':False,'reason':'insufficient_evidence','scope':'two model-reviewed object identities and tracked depth motion; proxy, not contact or off-support truth'}
        try:
            if type(step) is not int or not isinstance(track,dict) or not isinstance(review,dict):raise ValueError('bad input')
            if track.get('status')!='tracked' or track.get('eligible') is not True or track.get('motion_hypothesis') is not True or review.get('same_object') is not True or review.get('off_support') not in (True,None) or review.get('held_by_gripper') not in (True,None):raise ValueError('missing visual evidence')
            if type(review.get('held_by_gripper')) not in (bool,type(None)) or type(review.get('off_support')) not in (bool,type(None)):raise ValueError('bad visual status')
            if not (0<=float(track['mismatch_m'])<.025 and 0<=float(track['surface_hand_m'])<.08):raise ValueError('geometry conflict')
            h=np.asarray(track['hand_delta_m'],float);p=np.asarray(track['surface_delta_m'],float);anchor=track['anchor_step']
            if h.shape!=(3,) or p.shape!=(3,) or not np.isfinite(h).all() or not np.isfinite(p).all() or type(anchor) is not int or h[2]<=.02 or p[2]<=.025:raise ValueError('invalid geometry')
            if self.previous is None:
                self.previous=(step,anchor,h.copy(),p.copy());self.streak=1;result['reason']='first_observation';return result
            prev_step,prev_anchor,ph,pp=self.previous
            dh=h-ph;dp=p-pp
            if step<=prev_step or step-prev_step>32 or anchor!=prev_anchor or np.linalg.norm(dh)<.015 or np.linalg.norm(dp-dh)>.02:raise ValueError('inconsistent incremental motion')
            self.previous=(step,anchor,h.copy(),p.copy());self.streak+=1
            return {'confirmed':self.streak>=2,'reason':'two_reviewed_comotion_proxy_observations','streak':self.streak,'incremental_hand_m':float(np.linalg.norm(dh)),'incremental_residual_m':float(np.linalg.norm(dp-dh)),'scope':result['scope']}
        except (ValueError,TypeError,KeyError,OverflowError):
            self.reset();return result
