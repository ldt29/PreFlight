"""Observation-only, model-supervised XR1 development controller.

No simulator handle or evaluator score is accepted here. Model pixels are
triangulated using policy-camera calibration; uncertainty always disables guidance.
"""
import json, time
import numpy as np
from scipy.spatial.transform import Rotation
from agent1_contract import TargetMemory, admit
from core import CAMERAS, STATE_KEYS, triangulate
from planner import Planner, PlannerInfrastructureFailure, BudgetExhausted, TokenBudgetExhausted

class Agent1:
    def __init__(self, directory, instruction, policy_feedback=False, use_feedback=True):
        from pathlib import Path
        self.directory=Path(directory); self.directory.mkdir(parents=True,exist_ok=False)
        self.planner=Planner(self.directory/'planner',max_calls=12)
        self.instruction=instruction; self.memory=TargetMemory(); self.intent=None
        self.chunks=0; self.last_gripper=None; self.follow_count=0; self.previous=None
        self.grasp_confirmed=False; self.phase='grasp'; self.last_actions=[]
        self.policy_feedback=policy_feedback; self.use_feedback=use_feedback
        from policy_feedback_memory import FeedbackMemory
        self.feedback=FeedbackMemory(); self.last_decision={}

    def decision(self, obs, step, commanded_closed, candidate=None, candidate_seed=None):
        ee=np.asarray(obs[STATE_KEYS[0]],float); base=np.asarray(obs[STATE_KEYS[3]],float)
        quat=np.asarray(obs[STATE_KEYS[4]],float); width=float(np.abs(obs[STATE_KEYS[2]]).sum())
        event=self.last_gripper is not None and bool(commanded_closed)!=self.last_gripper
        self.last_gripper=bool(commanded_closed)
        if not commanded_closed or width < .006:
            self.follow_count=0; self.grasp_confirmed=False
            if self.phase=='place': self.phase='recover'
        call=(self.intent is None or self.chunks%4==0 or event) and self.planner.attempt_count<12
        error=None; local=None; reason='reuse_without_fresh_target'; decision=None
        if self.policy_feedback:
            candidate=np.asarray(candidate, dtype=float)
            if candidate.shape != (16,12) or not np.isfinite(candidate).all(): raise ValueError('invalid candidate')
        if call:
            prompt=('You supervise a frozen robot policy. Use only these current left, right and wrist camera images and proprioception. '
              'Task: '+self.instruction+'\nCurrent phase: '+self.phase+'; memory: '+json.dumps(self.memory.snapshot(step))+
              '\nProprioception: '+json.dumps({'ee_base':ee.tolist(),'base_world':base.tolist(),'gripper_width':width,'command_closed':bool(commanded_closed),'grasp_confirmed_by_motion':self.grasp_confirmed,'recent_actions':self.last_actions[-4:]})+
              '\nReturn JSON with exactly keys phase,target_id,label,part,left_pixel,right_pixel,confidence,mode,strength,rationale,completion_criterion. '
              'phase is observe, grasp, place or recover. target_id is grasp_object or place_target. Locate the SAME visible point in left and right images as [x,y] in the attached 192x192 images, or null if uncertain. '
              'confidence is 0..1, mode is G1, G2 or none, strength 0..1. Guide only when useful and localization reliable. '
              'Never assume an object is held from gripper command alone; place requires confirmed motion. Do not claim task success.')
            if self.policy_feedback:
                prompt=prompt.replace('rationale,completion_criterion.', 'rationale,completion_criterion,expected_effect.')
                prompt += ('\nUnexecuted candidate, 16 policy steps x 12 decoded normalized action dimensions: '+json.dumps(candidate.tolist())+
                  '; seed: '+str(candidate_seed)+'; dimensions 0:3 EE normalized, 7:10 base normalized; do not interpret as world coordinates or metres.'+
                  '\nPrior intervention observations (descriptive, not proof of causality or success): '+json.dumps([r for r in self.feedback.snapshot() if r['guide'].get('active')][-4:] if self.use_feedback else []))
            try:
                keys=('phase','target_id','label','part','left_pixel','right_pixel','confidence','mode','strength','rationale','completion_criterion')
                if self.policy_feedback: keys += ('expected_effect',)
                decision=self.planner.call(prompt,[(k,obs[CAMERAS[k]]) for k in ('left','right','wrist')],keys)
                if self.policy_feedback and (not isinstance(decision.get('expected_effect'),str) or not decision['expected_effect'].strip()): raise ValueError('missing expected effect')
                self.intent=decision
                if decision['target_id'] not in ('grasp_object','place_target'):raise ValueError('invalid target identity')
                if not isinstance(decision['label'],str) or not decision['label']:raise ValueError('invalid label')
                
                if (decision['phase']=='place') != (decision['target_id']=='place_target'):raise ValueError('phase and target mismatch')
                left=(np.asarray(decision['left_pixel'],float)*256/192).tolist(); right=(np.asarray(decision['right_pixel'],float)*256/192).tolist()
                geo=triangulate(left,right); confidence=min(float(decision['confidence']), max(0.,1.-geo['ray_gap_m']/.08))
                if not 0<=confidence<=1:raise ValueError('invalid confidence')
                local=np.asarray(geo['xyz_base']); rot=Rotation.from_quat(quat); world=base+rot.apply(local); ee_world=base+rot.apply(ee)
                if decision['target_id']=='grasp_object' and self.previous is not None and commanded_closed and width>=.014:
                    old_world,old_ee=self.previous; delta=ee_world-old_ee; objdelta=world-old_world
                    follows=np.linalg.norm(delta)>.015 and np.linalg.norm(objdelta-delta)<.04 and np.linalg.norm(world-ee_world)<.15
                    self.follow_count=self.follow_count+1 if follows else 0
                    self.grasp_confirmed=self.follow_count>=2
                if decision['target_id']=='grasp_object':self.previous=(world,ee_world)
                self.memory.update(decision['target_id'],decision['label'],'base',local.tolist(),confidence,step,{'source':'model_stereo','left':decision['left_pixel'],'right':decision['right_pixel'],'ray_gap_m':geo['ray_gap_m'],'part':decision['part']})
                if decision['phase']=='place' and self.grasp_confirmed:self.phase='place'
                elif decision['phase'] in ('grasp','recover','observe'):self.phase=decision['phase']
                context,reason=admit(decision,self.memory,step,self.grasp_confirmed)
                if context:
                    context['strength'] *= 20. if context['mode']=='G1' else 1.
                    context['requested_mode']=context['mode']
                else:context=None
            except (ValueError,TypeError,KeyError,IndexError,PlannerInfrastructureFailure,BudgetExhausted,TokenBudgetExhausted) as exc:
                context=None;error=repr(exc);reason='model_or_localization_failure'
        else: context=None
        row={'step':step,'time_ns':time.time_ns(),'model_call':call,'decision':decision,'current_phase':self.phase,'grasp_confirmed':self.grasp_confirmed,'follow_count':self.follow_count,'memory':self.memory.snapshot(step),'proprio':{'ee_base':ee.tolist(),'base_world':base.tolist(),'gripper_width':width,'command_closed':bool(commanded_closed)},'admission':reason,'guide_context':context,'error':error}
        with (self.directory/'decisions.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        self.last_decision={'model_call':call,'decision':decision,'admission':reason,'error':error}
        self.chunks+=1
        return context
