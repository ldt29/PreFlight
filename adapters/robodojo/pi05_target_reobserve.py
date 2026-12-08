"""Exploratory temporal consistency from observation-derived world points."""
import math
import numpy as np

class TargetReobserveGate:
    def __init__(self, jump_m=.06, agreement_m=.02):
        self.jump_m=float(jump_m);self.agreement_m=float(agreement_m)
        self.role=None;self.last=None;self.pending=None;self.pending_velocity=None
    def check(self,role,xyz,frame_hash,chunk):
        p=np.asarray(xyz,dtype=float)
        if not isinstance(role,str) or p.shape!=(3,) or not np.isfinite(p).all() or not isinstance(frame_hash,str) or len(frame_hash)!=64 or type(chunk) is not int or chunk<0:
            raise ValueError("invalid observation target")
        if role!=self.role:
            self.role=role;self.last=p.copy();self.pending=None;self.pending_velocity=None
            return {"accepted":True,"reason":"first_target_for_role","scope":"observation hypothesis, not truth"}
        jump=float(np.linalg.norm(p-self.last))
        if jump<=self.jump_m:
            self.last=p.copy();self.pending=None;self.pending_velocity=None
            return {"accepted":True,"reason":"consistent_with_last","jump_m":jump}
        velocity=None
        if self.pending is not None:
            prior,prior_hash,prior_chunk=self.pending
            if chunk==prior_chunk+1 and prior_hash!=frame_hash:
                velocity=p-prior
                agreement=float(np.linalg.norm(velocity))
                if agreement<=self.agreement_m:
                    self.last=p.copy();self.pending=None;self.pending_velocity=None
                    return {"accepted":True,"reason":"reobserved_consistent_jump","jump_m":jump,"agreement_m":agreement}
                if self.pending_velocity is not None:
                    previous=self.pending_velocity
                    prev_speed=float(np.linalg.norm(previous));speed=agreement
                    if .005<=prev_speed<=.05 and .005<=speed<=.05:
                        cosine=float(np.dot(previous,velocity)/(prev_speed*speed))
                        speed_change=abs(speed-prev_speed)
                        if cosine>=.7 and speed_change<=.02:
                            self.last=p.copy();self.pending=None;self.pending_velocity=None
                            return {"accepted":True,"reason":"three_frame_consistent_motion","jump_m":jump,"speed_m_per_chunk":speed,"direction_cosine":cosine,"scope":"visual motion hypothesis, not verified object identity"}
        self.pending=(p.copy(),frame_hash,chunk);self.pending_velocity=None if velocity is None else velocity.copy()
        return {"accepted":False,"reason":"large_jump_needs_distinct_reobservation","jump_m":jump}
