"""Short reobservation window after repeated adverse nominal progress.

Progress is relative to a previous target hypothesis; it is not causal proof,
object tracking, grasp detection or a replacement for collision checks.
"""
import math

class FeedbackRecovery:
    def __init__(self):
        self.bad_streak=0
        self.last_feedback_step=None
    def observe(self, feedback):
        if not isinstance(feedback,dict):
            return {'reobserve':False,'bad_streak':self.bad_streak,'reason':'no_feedback'}
        status=feedback.get('status')
        if status=='previous_block_unguided':
            self.bad_streak=0
            return {'reobserve':False,'bad_streak':0,'reason':'unguided_block_observed'}
        if status!='observed':
            self.bad_streak=0
            return {'reobserve':False,'bad_streak':0,'reason':'feedback_unavailable'}
        step=feedback.get('previous_step');delta=feedback.get('distance_change_m')
        if type(step) is not int or isinstance(delta,bool) or not isinstance(delta,(int,float)) or not math.isfinite(delta):
            self.bad_streak=0
            return {'reobserve':False,'bad_streak':0,'reason':'invalid_feedback'}
        if step==self.last_feedback_step:
            return {'reobserve':False,'bad_streak':self.bad_streak,'reason':'feedback_already_seen'}
        self.last_feedback_step=step
        self.bad_streak=self.bad_streak+1 if delta>.01 and feedback.get('replan') is True else 0
        if self.bad_streak>=2:
            self.bad_streak=0
            return {'reobserve':True,'bad_streak':0,'reason':'two_guided_blocks_with_observed_distance_increase'}
        return {'reobserve':False,'bad_streak':self.bad_streak,'reason':'tracking'}
