"""Open-gripper reuse of a currently tracked, agent-approved surface."""
import copy,math
import numpy as np

def reuse(context,track,ee,step,closed,event,phase):
 if context is None:return None,'no_prior_approved_surface'
 if event or closed or phase!='grasp':return None,'phase_or_gripper_changed'
 if track.get('status')!='tracked':return None,'track_unavailable'
 xyz=np.asarray(track.get('surface_base'),float);hand=np.asarray(ee,float)
 if xyz.shape!=(3,) or hand.shape!=(3,) or not np.isfinite(xyz).all() or not np.isfinite(hand).all():return None,'invalid_geometry'
 distance=float(np.linalg.norm(xyz-hand))
 if not .04<=distance<=.5:return None,'near_contact_or_unreachable'
 new=copy.deepcopy(context['guide']);new['entry']['center']=xyz.tolist();new['entry']['source']='agent1_tracked_surface';new['entry']['last_seen_step']=step;new['entry']['confidence']=min(float(new['entry']['confidence']),.5)
 new['strength']=float(new['strength'])*.5
 if not math.isfinite(new['strength']) or new['strength']<=0:return None,'invalid_strength'
 return new,'tracked_surface_reuse'

def may_store_approved_surface(*, mono, side, stereo_seed, target_id, phase, closed, tracker):
    """Only reuse a model-approved grasp target when tracking was actually initialized."""
    if target_id != "grasp_object" or phase != "grasp" or closed or tracker is None or tracker.state is None:
        return False
    return bool((mono and side in ("left", "right")) or (not mono and isinstance(stereo_seed, dict) and stereo_seed.get("status") == "seeded"))


def tracking_loss_requires_replan(follow):
    """One-shot signal: these statuses clear the track and won't repeat while disabled."""
    return isinstance(follow, dict) and follow.get("status") in ("track_rejected", "stale_or_missing_frame", "identical_frame")


def should_review_visible_hold(follow, closed, width):
    """Request visual review only; closed/near are not confirmation of a grasp."""
    try:
        distance=float(follow.get("surface_hand_m"));width=float(width)
        return bool(follow.get("status")=="tracked" and closed and math.isfinite(width) and width>=.006 and math.isfinite(distance) and 0<=distance<.08)
    except (AttributeError,TypeError,ValueError,OverflowError):
        return False


class StrictVisibleHold:
    """Require affirmative visual evidence in two distinct nearby observations."""
    def __init__(self):self.reset()
    def reset(self):self.previous=None;self.streak=0
    def update(self, step, review):
        valid=type(step) is int and isinstance(review,dict) and all(review.get(k) is True for k in ("same_object","held_by_gripper","off_support"))
        if not valid:self.reset();return False
        if self.previous is None or not 0<step-self.previous<=32:self.streak=1
        else:self.streak+=1
        self.previous=step
        return self.streak>=2


class LateralComotionGate:
    """Two reviews and two moving observations, with explicit off-support evidence."""
    def __init__(self):self.reset()
    def reset(self):self.previous=None
    def update(self, step, track, review):
        try:
            if type(step) is not int or not isinstance(track,dict) or not isinstance(review,dict):raise ValueError()
            if track.get("lateral_motion_hypothesis") is not True or track.get("lateral_eligible") is not True or review.get("same_object") is not True or review.get("held_by_gripper") not in (True,None) or review.get("off_support") not in (True,None):raise ValueError()
            h=np.asarray(track["lateral_hand_delta_m"],float);p=np.asarray(track["lateral_surface_delta_m"],float);anchor=track["lateral_anchor_step"];d=float(track["surface_hand_m"])
            if h.shape!=(3,) or p.shape!=(3,) or not np.isfinite(h).all() or not np.isfinite(p).all() or type(anchor) is not int or not math.isfinite(d) or not 0<=d<.08 or np.linalg.norm(h)<=.02 or np.linalg.norm(p)<=.02 or np.linalg.norm(h-p)>=.02:raise ValueError()
            off=review.get("off_support") is True
            if self.previous is None:self.previous=(step,anchor,h,p,off);return False
            old,old_anchor,oh,op,prior_off=self.previous
            if not 0<step-old<=32 or anchor!=old_anchor or np.linalg.norm(h-oh)<.015 or np.linalg.norm((p-op)-(h-oh))>=.02:raise ValueError()
            self.previous=(step,anchor,h,p,off or prior_off)
            return bool(off or prior_off)
        except (ValueError,TypeError,KeyError,OverflowError):self.reset();return False
