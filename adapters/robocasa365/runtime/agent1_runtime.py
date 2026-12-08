"""Observation-only, model-supervised XR1 development controller.

No simulator handle or evaluator score is accepted here. Model pixels are
triangulated using policy-camera calibration; uncertainty always disables guidance.
"""
import json, time, hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from agent1_contract import TargetMemory, admit, base_frame_token
from core import CAMERAS, STATE_KEYS, triangulate
from planner import Planner, PlannerInfrastructureFailure, BudgetExhausted, TokenBudgetExhausted

class Agent1:
    def __init__(self, directory, instruction, policy_feedback=False, use_feedback=True, camera_clip=None, planner_instance=None, episode_horizon=3000, guidance_condition='absolute_waypoints', candidate_visible=True):
        from pathlib import Path
        self.directory=Path(directory); self.directory.mkdir(parents=True,exist_ok=False)
        self.planner=planner_instance if planner_instance is not None else Planner(self.directory/'planner',max_calls=128,token_cap=100_000_000)
        if planner_instance is not None: self.planner.initialize(self.directory/'planner')
        self.instruction=instruction; self.memory=TargetMemory(); self.intent=None
        if type(episode_horizon) is not int or episode_horizon < 1:raise ValueError('invalid episode horizon')
        self.episode_horizon=episode_horizon
        self.chunks=0; self.last_gripper=None; self.follow_count=0; self.previous=None
        self.grasp_confirmed=False; self.phase='grasp'; self.last_actions=[]
        self.policy_feedback=policy_feedback; self.use_feedback=use_feedback; self.camera_clip=camera_clip
        self.candidate_visible=bool(candidate_visible)
        if not self.candidate_visible and (guidance_condition!='relative_candidate_edit' or use_feedback):
            raise ValueError('candidate-blind relative control requires masked feedback')
        from xr1_feedback_memory import FeedbackMemory
        self.feedback=FeedbackMemory(); self.last_decision={}; self.visual_intervention_feedback=None; self.previous_waypoint_view=None; self.abstained_review_wrist=None
        from xr1_feedback_recovery import FeedbackRecovery
        self.feedback_recovery=FeedbackRecovery()
        from xr1_far_track_recovery import FarTrackRecovery
        self.far_track_recovery=FarTrackRecovery()
        from xr1_visual_follow import VisualFollow
        self.visual_follow=VisualFollow(camera_clip,self.directory/'visual_follow_evidence') if camera_clip is not None else None
        self.visual_grasp_confirmed=False
        from xr1_temporal_grasp_gate import TemporalGraspGate
        self.temporal_grasp_gate=TemporalGraspGate()
        from xr1_tracked_reuse import StrictVisibleHold
        self.strict_visible_hold=StrictVisibleHold()
        from xr1_tracked_reuse import LateralComotionGate
        self.lateral_gate=LateralComotionGate()
        from xr1_grasp_conflict import GraspConflict
        self.grasp_conflict=GraspConflict()
        self.reusable_target=None
        self.pending_grasp_replan=False
        from xr1_approach_only import ApproachOnly
        if guidance_condition not in ('absolute_waypoints', 'relative_candidate_edit'):raise ValueError('unsupported guidance condition')
        self.guidance_condition=guidance_condition
        if guidance_condition=='relative_candidate_edit':
            from xr1_relative_phase import RelativeApproachOnly
            self.approach_only=RelativeApproachOnly()
        else:self.approach_only=ApproachOnly()
        from xr1_bounded_relocalize import RelocalizeRetry
        self.relocalize_retry=RelocalizeRetry()
        from xr1_missing_surface_retry import MissingSurfaceRetry
        self.missing_surface_retry=MissingSurfaceRetry()

    def _decision_age_telemetry(self):
        now=time.monotonic();stamp=getattr(self,'observation_received_monotonic_s',None)
        age=now-stamp if isinstance(stamp,(float,int)) and not isinstance(stamp,bool) and np.isfinite(stamp) else None
        return {'observation_to_decision_s':age,'observation_timestamp_scope':'policy observation received by episode adapter; not sensor capture','age_guard_version':'no_age_rejection_20261109'}

    def decision(self, obs, step, commanded_closed, candidate=None, candidate_seed=None):
        # Reject unreliable visual evidence before planner or tracked-target reuse.
        from xr1_view_quality import inspect_views
        quality=inspect_views({side:obs[CAMERAS[side]] for side in ("left","right","wrist") if CAMERAS[side] in obs})
        if not quality["ok"]:
            self.previous_waypoint_view=None;self.abstained_review_wrist=None
            self.feedback_recovery.observe({"status":"invalid_or_incomplete_feedback"})
            self.far_track_recovery.observe({"status":"disabled"},bool(commanded_closed),step)
            self.reusable_target=None
            if self.visual_follow is not None:self.visual_follow.reset()
            self.strict_visible_hold.reset();self.lateral_gate.reset()
            self.visual_grasp_confirmed=False;self.grasp_confirmed=False
            if self.phase=="place":self.phase="recover"
            self.last_gripper=bool(commanded_closed);self.pending_grasp_replan=True
            row={"step":step,"time_ns":time.time_ns(),"model_call":False,"decision":None,
                 "current_phase":self.phase,"grasp_confirmed":False,"admission":"observation_quality_rejected",
                 "guide_context":None,"error":None,"view_quality":quality}
            row.update(self._decision_age_telemetry())
            with (self.directory/"decisions.jsonl").open("a") as f:f.write(json.dumps(row,allow_nan=False)+chr(10))
            self.last_decision={"model_call":False,"decision":None,"admission":row["admission"],"candidate_check":{"status":"observation_quality_rejected","skip":False},"error":None,"view_quality":quality}
            self.chunks+=1
            return None
        if self.approach_only.stopped is not None:
            reason='approach_only_'+self.approach_only.stopped
            gate={'allowed':False,'reason':self.approach_only.stopped,'standoff_m':.15,'scope':'irreversible first-approach handoff; no contact/IK/collision certification'}
            self.last_approach_gate=gate;self.reusable_target=None
            row={'step':step,'time_ns':time.time_ns(),'model_call':False,'decision':None,
                 'current_phase':self.phase,'grasp_confirmed':self.grasp_confirmed,
                 'admission':reason,'guide_context':None,'error':None,'approach_gate':gate,
                 'review_budget':{'allowed':False,'reason':'outside_approach_phase'},'review_requested':False}
            row.update(self._decision_age_telemetry())
            with (self.directory/'decisions.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+chr(10))
            self.last_decision={'model_call':False,'decision':None,'admission':reason,'candidate_check':{'status':'outside_approach_phase','skip':False},'error':None}
            self.chunks+=1
            return None
        previous_waypoint_view=self.previous_waypoint_view if self.policy_feedback and self.use_feedback else None
        self.previous_waypoint_view=(step,np.asarray(obs[CAMERAS['wrist']]).copy()) if self.policy_feedback and self.use_feedback else None
        ee=np.asarray(obs[STATE_KEYS[0]],float); base=np.asarray(obs[STATE_KEYS[3]],float)
        quat=np.asarray(obs[STATE_KEYS[4]],float); width=float(np.abs(obs[STATE_KEYS[2]]).sum())
        previous_grasp_confirmed=bool(self.grasp_confirmed)
        event=self.last_gripper is not None and bool(commanded_closed)!=self.last_gripper
        self.last_gripper=bool(commanded_closed)
        if not commanded_closed or width < .006:
            self.strict_visible_hold.reset();self.lateral_gate.reset()
            self.visual_grasp_confirmed=False
            self.follow_count=0; self.grasp_confirmed=False
            if self.phase=='place': self.phase='recover'
        visual_follow={'status':'disabled'}
        if self.visual_follow and self.visual_follow.state is not None:
            side=self.visual_follow.state['side']
            if side == 'wrist':
                visual_follow=self.visual_follow.observe(obs[CAMERAS[side]],obs[CAMERAS[side]+'_depth'],base,quat,ee,step,commanded_closed,width,hand_quat=obs[STATE_KEYS[1]])
            else:
                visual_follow=self.visual_follow.observe(obs[CAMERAS[side]],obs[CAMERAS[side]+'_depth'],base,quat,ee,step,commanded_closed,width)
            revoked=False
            if self.grasp_confirmed:
                conflict=self.grasp_conflict.update(visual_follow)
                visual_follow['grasp_conflict']=conflict
                if conflict['revoke']:
                    self.grasp_confirmed=False;self.visual_grasp_confirmed=False
                    self.follow_count=0;self.previous=None;self.reusable_target=None
                    self.strict_visible_hold.reset();self.lateral_gate.reset();self.temporal_grasp_gate.reset();self.visual_follow.reset();self.intent=None
                    self.phase='recover';revoked=True
            else:
                self.grasp_conflict.reset()
            from xr1_tracked_reuse import should_review_visible_hold
            visible_hold_review=should_review_visible_hold(visual_follow, bool(commanded_closed), width)
            visual_follow['visible_hold_review_requested']=visible_hold_review
            if not revoked and (visual_follow.get('motion_hypothesis') or visual_follow.get('lateral_motion_hypothesis') or visible_hold_review) and self.planner.attempt_count<self.planner.max_calls:
                try:
                    prompt=('Compare the earlier and current robot camera images and the current wrist image. '
                      'Task: '+self.instruction+'. A visual tracker follows a surface near the gripper; any suggested co-motion is only a hypothesis and may track background or the gripper itself. '
                      'A closed command and proximity are not evidence of holding. '
                      'Return JSON keys same_object_status, holding_status, off_support_status and rationale. '
                      'Each status must be visibly_yes, visibly_no or not_visible. Use not_visible whenever the evidence is obscured or unclear; visibly_no requires a clearly visible contradiction. '
                      'Do not infer holding from the gripper closing or motion hypothesis alone.')
                    state=self.visual_follow.state
                    from xr1_follow_crop import crop
                    from xr1_review_frame_order import earlier_frame
                    earlier_rgb, earlier_pixel, earlier_source = earlier_frame(state, step)
                    visual_follow['review_earlier_source'] = earlier_source
                    old_crop,old_meta=crop(earlier_rgb,earlier_pixel)
                    new_crop,new_meta=crop(obs[CAMERAS[side]],state.get('pixel'))
                    review_images=[('earlier',earlier_rgb)]
                    if earlier_source == 'anchor' and state.get('review_previous_rgb') is not None:
                        prompt += ' The second full camera image is the immediately previous observed frame; inspect the temporal sequence, not a separate camera.'
                        review_images.append(('previous',state['review_previous_rgb']))
                    review_images += [('current',obs[CAMERAS[side]]),('wrist',obs[CAMERAS['wrist']])]
                    visual_follow['review_crops']={'earlier':old_meta,'current':new_meta}
                    if old_crop is not None and new_crop is not None:
                        prompt += ' Two extra images are magnified crops of the earlier and current views around an uncertain tracked surface; they contain no additional independent evidence. Inspect the task-relevant object, support and gripper at full and cropped scale; use not_visible if actual holding or clearance remains unclear.'
                        review_images += [('earlier_crop',old_crop),('current_crop',new_crop)]
                    labels=self.planner.call(prompt,review_images,('same_object_status','holding_status','off_support_status','rationale'))
                    from xr1_visual_evidence_labels import parse as parse_visual_evidence
                    answer=parse_visual_evidence(labels)
                    visual_follow['review_evidence_labels']=labels
                    strict_confirmed=self.visual_follow.review(answer)
                    temporal=self.temporal_grasp_gate.update(visual_follow,answer,step)
                    if visible_hold_review:
                        still_review_confirmed=self.strict_visible_hold.update(step,answer)
                    else:
                        self.strict_visible_hold.reset()
                        still_review_confirmed=False
                    lateral_confirmed=self.lateral_gate.update(step,visual_follow,answer)
                    visual_follow['lateral_comotion_confirmed']=lateral_confirmed
                    self.visual_grasp_confirmed=bool(strict_confirmed or temporal['confirmed'] or still_review_confirmed or lateral_confirmed)
                    visual_follow['strict_visible_hold_confirmed']=still_review_confirmed
                    self.grasp_confirmed=self.visual_grasp_confirmed
                    visual_follow['review']=answer
                    visual_follow['positive_reviews']=self.visual_follow.positives
                    visual_follow['temporal_grasp_evidence']=temporal
                except (ValueError,TypeError,KeyError,IndexError,PlannerInfrastructureFailure,BudgetExhausted,TokenBudgetExhausted) as exc:
                    self.visual_follow.positives=0
                    self.strict_visible_hold.reset();self.lateral_gate.reset()
                    self.temporal_grasp_gate.reset()
                    visual_follow['review_error']=repr(exc)
            elif not visual_follow.get('motion_hypothesis'):
                self.strict_visible_hold.reset();self.lateral_gate.reset()
                self.temporal_grasp_gate.reset()
        else:
            if self.grasp_confirmed:
                visual_follow['grasp_conflict']=self.grasp_conflict.update(visual_follow)
                self.grasp_confirmed=False;self.visual_grasp_confirmed=False
                self.follow_count=0;self.previous=None;self.reusable_target=None;self.intent=None
                self.phase='recover'
            self.strict_visible_hold.reset();self.lateral_gate.reset()
            self.temporal_grasp_gate.reset()
        if getattr(self,'guidance_condition','absolute_waypoints')=='relative_candidate_edit':
            from xr1_relative_agent import decision as relative_decision
            return relative_decision(self,obs,step,commanded_closed,candidate,candidate_seed)
        from xr1_feedback_progress import assess
        progress_feedback=assess(self.feedback.recent(1)) if self.policy_feedback and self.use_feedback else {'status':'disabled'}
        post_guidance_reobserve = progress_feedback.get('status') == 'observed'
        if progress_feedback.get('replan'):self.reusable_target=None
        recovery=self.feedback_recovery.observe(progress_feedback) if self.policy_feedback and self.use_feedback else {'reobserve':False,'reason':'feedback_disabled'}
        grasp_event = (bool(self.grasp_confirmed) != previous_grasp_confirmed) or self.pending_grasp_replan
        self.pending_grasp_replan=False
        grasp_before_planning=bool(self.grasp_confirmed)
        from xr1_review_schedule import periodic_review
        periodic=periodic_review(self.chunks)
        retry=self.relocalize_retry.consume(periodic)
        missing_retry=self.missing_surface_retry.consume(periodic)
        from xr1_tracked_reuse import tracking_loss_requires_replan
        far_track=self.far_track_recovery.observe(visual_follow,bool(commanded_closed),step)
        if far_track['reacquire'] and self.visual_follow is not None:
            self.visual_follow.reset()
            self.reusable_target=None
        tracking_loss=tracking_loss_requires_replan(visual_follow) or far_track['reacquire']
        if tracking_loss:self.reusable_target=None
        local_depth_reselection=None
        stereo_consensus=None
        call_requested=(self.intent is None or self.reusable_target is None or periodic or event or post_guidance_reobserve or progress_feedback.get('replan',False) or retry or missing_retry or grasp_event or tracking_loss)
        from xr1_review_budget import review_budget
        review_allocation=review_budget(step,self.episode_horizon,self.planner.attempt_count,self.planner.max_calls,priority=bool(event or grasp_event))
        call=call_requested and review_allocation['allowed']
        abstain_track_seed={'status':'not_attempted'}
        error=None; local=None; reason='reuse_without_fresh_target'; decision=None; wrist_review=None; wrist_crosscheck=None
        if self.policy_feedback:
            candidate=np.asarray(candidate, dtype=float)
            if candidate.shape != (16,12) or not np.isfinite(candidate).all(): raise ValueError('invalid candidate')
        if call:
            # A fresh review supersedes any surface approved by an earlier decision.
            self.reusable_target=None
            self.reusable_target=None
            from xr1_model_memory_view import visible_memory
            prompt=('You supervise a frozen robot policy. Use only these current left, right and wrist camera images and proprioception. '
              'Do not veto a proposal solely because an observation or memory is old; use observable identity, visibility and geometry evidence. '
              'Task: '+self.instruction+'\nCurrent phase: '+self.phase+'; memory: '+json.dumps(visible_memory(self.memory.snapshot(step)))+
              '\nProprioception: '+json.dumps({'ee_base':ee.tolist(),'base_world':base.tolist(),'gripper_width':width,'command_closed':bool(commanded_closed),'grasp_confirmed_by_motion':self.grasp_confirmed,'recent_actions':self.last_actions[-4:] if self.use_feedback else []})+
              '\nReturn JSON with exactly keys phase,target_id,label,part,left_pixel,right_pixel,wrist_pixel,confidence,mode,strength,rationale,completion_criterion. '
              'phase is observe, grasp, place, interact or recover. target_id is grasp_object, place_target or interaction_target. Use interact and interaction_target for a visible surface that must be operated without holding an object. Do not infer interaction completion from a target or command; reassess the resulting observation. For the current task stage, locate the SAME visible physical interaction surface in the left and right images as [x,y] in the attached 256x256 images. Avoid the empty center of a hollow opening. If it is visible in only one view, return that point and null for the other; synchronized depth supports a single-view hypothesis. Also provide wrist_pixel as [x,y] in the wrist image when the same target surface is clearly visible there, otherwise null. Return null for any view where the target point is not visible; do not invent correspondence. '
              'confidence is 0..1, mode is G1, G2 or none, strength 0..1. During the first observable noncontact approach only, propose guidance by default and choose how to guide. Guidance stops at a 0.15 m EE-to-target-surface stand-off, before pre-contact. Contact, operation, grasp, transfer and place execute the VLA candidate. Do not propose a path entering that stand-off; do not infer contact from this geometric proxy. If no previously approved surface exists, propose a current visible target and use the candidate endpoint when provided as an adjustable prior, never as identity or depth proof. Veto only for stated observable evidence: the candidate endpoint is concretely on target, the target is not visible, or identity is contradicted. Bare uncertainty or a claim that the candidate looks fine is not a veto. State target source and evidence in rationale. Host localization and checks remain authoritative. '
              'Never assume an object is held from gripper command alone; place requires confirmed motion. Do not claim task success.')
            if grasp_event:
                prompt += ('\nGrasp evidence has changed on this observation. A motion-based confirmation may be only a visual co-motion proxy: it does not establish contact or clearance. Reassess the current task stage and select guidance only if supported by current observations.')
            if missing_retry:
                prompt += "\nThe previous review abstained; use only this new observation to recheck whether a reliable target is now visible. Abstain again if uncertain."
            if retry:
                previous = self.last_decision.get('decision') or {}
                from xr1_native_resolution_pixels import prior_pixels_for_model
                prior_pixels = prior_pixels_for_model(previous)
                prompt += ('\nThe immediately preceding localization was rejected because the left/right rays did not correspond. '
                    'Previous image pixels, which may differ after robot motion: '+json.dumps(prior_pixels)+'. '
                    'Reexamine the current images; choose matching physical surface points only if confident. '
                    'Otherwise propose a single reliably visible surface and set the other camera pixel null, '
                    'or abstain. Depth and geometry will be checked; never invent visibility.')
            if self.policy_feedback:
                from xr1_candidate_prompt import prompt_candidate
                prompt=prompt.replace('rationale,completion_criterion.', 'rationale,completion_criterion,expected_effect,candidate_assessment.')
                prompt += ('\nUnexecuted candidate, 16 policy steps x 12 decoded normalized action dimensions, rounded to four decimal places for display: '+json.dumps(prompt_candidate(candidate))+
                  '; seed: '+str(candidate_seed)+'; dimensions 0:3 EE normalized, 7:10 base normalized; do not interpret as world coordinates or metres.'+
                  '\nCandidate assessment must be a JSON object with exactly direction and evidence. direction is toward, away, stationary or uncertain and describes the candidate nominal end-effector path relative to the selected visible surface; use uncertain when image projection, target identity or motion is unclear. evidence is a short grounded explanation; this is an approximate visual hypothesis, not actual execution.\nLatest observed EE distance feedback (target may have moved; not causal): '+json.dumps(progress_feedback)+'\nPrior intervention observations (descriptive, not proof of causality or success): '+json.dumps(self.feedback.guided_recent(4) if self.use_feedback else []))
            try:
                keys=('phase','target_id','label','part','left_pixel','right_pixel','wrist_pixel','confidence','mode','strength','rationale','completion_criterion')
                if self.policy_feedback: keys += ('expected_effect','candidate_assessment')
                images=[(k,obs[CAMERAS[k]]) for k in ('left','right','wrist')]
                if self.policy_feedback and self.use_feedback and self.abstained_review_wrist is not None:
                    previous_step,previous_wrist=self.abstained_review_wrist
                    images.append(('abstained_review_previous_wrist',previous_wrist))
                    prompt += ('\nThe additional abstained_review_previous_wrist is the wrist image from a prior review at control step '+str(previous_step)+'; it is historical context, not a current observation or independent proof of identity, depth, contact or grasp. Use it only to interpret the current images. Never localize a currently hidden surface from it; use null or none when current identity is uncertain.')
                if self.use_feedback and self.visual_intervention_feedback is not None:
                    from xr1_visual_intervention_feedback import image_pair
                    pair=image_pair(self.visual_intervention_feedback)
                    if pair:
                        prompt += ('\nAdditional last_guidance_before_wrist and last_guidance_after_wrist show observed views immediately before and after the latest executed guided prefix at control steps '+str(self.visual_intervention_feedback['from_step'])+' and '+str(self.visual_intervention_feedback['to_step'])+'. Compare these historical views with the current views without rejecting a proposal solely for age. Visual change does not establish cause, object identity, grasp, contact or task success.')
                        images.extend(pair)
                if self.policy_feedback:
                    from xr1_candidate_overlay import overlay
                    previews={}
                    for side in ('left','right'):
                        rendered,points=overlay(obs[CAMERAS[side]],candidate,ee,side);images.append((side+'_candidate_preview',rendered));previews[side]=points
                    prompt+='\nThe additional left_candidate_preview and right_candidate_preview show red dots at nominal predicted end-effector positions for candidate steps 4, 8, 12, 16. These are approximate projections from a calibrated action proxy, not actual future motion, object contact, or a demonstrated outcome; use the unmarked full views to assess the scene. Preview pixel coordinates below use the original 256x256 camera image, while your left_pixel and right_pixel answers must use the attached 256x256 image: '+json.dumps(previews)
                from xr1_native_resolution_pixels import map_decision
                decision_prompt=prompt
                decision_images=images
                decision=map_decision(self.planner.call(prompt,images,keys))
                from xr1_focused_review_policy import review_needed
                if decision.get('mode')=='none' and not review_needed(decision):
                    wrist_review={'trigger':'initial_abstention','skipped':'no_visible_target_and_low_confidence','initial_decision':decision}
                if decision.get("mode")=="none" and decision.get("phase") in ("grasp","observe","recover","interact") and self.planner.attempt_count<self.planner.max_calls and review_needed(decision):
                    original=decision
                    focused=(prompt+"\nYour initial decision abstained: "+str(original.get("rationale", ""))+". Independently reexamine the wrist image and the other views. A visible, identifiable task-target surface in the wrist image may be proposed with wrist_pixel and with null exterior pixels. Do not use a hidden surface, assume a grasp, or infer a target from prior memory; keep mode none when uncertain. Return the same complete JSON schema.")
                    from xr1_focused_review_crop import current_hypothesis_crop
                    crops=current_hypothesis_crop(original,images)
                    decision_images=images+crops
                    if crops:
                        focused += ("\nThe labeled focused_same_observation crop magnifies pixels from the current full image around your initial uncertain hypothesis. It adds no independent evidence and does not prove identity, contact, grasp or clearance. Review the original views as well. Return all pixels in the original 256x256 image coordinates, never crop coordinates; abstain when uncertain.")
                    decision_prompt=focused
                    decision=map_decision(self.planner.call(focused,decision_images,keys))
                    wrist_review={"trigger":"initial_abstention","initial_decision":original,"review_decision":decision}
                if self.policy_feedback and (not isinstance(decision.get('expected_effect'),str) or not decision['expected_effect'].strip()): raise ValueError('missing expected effect')
                if self.policy_feedback:
                    from xr1_candidate_assess_contract import valid_assessment
                    if not valid_assessment(decision.get('candidate_assessment')):raise ValueError('invalid candidate assessment')
                self.intent=decision
                if decision['target_id'] not in ('grasp_object','place_target','interaction_target'):raise ValueError('invalid target identity')
                if not isinstance(decision['label'],str) or not decision['label']:raise ValueError('invalid label')
                
                from xr1_phase_target_contract import validate_phase_target
                validate_phase_target(decision)
                if decision.get("mode")=="none":
                    from xr1_abstain_track_seed import seed_abstention
                    abstain_track_seed=seed_abstention(self.visual_follow,decision,wrist_review,obs,CAMERAS,base,quat,ee,step,commanded_closed,width,hand_quat=obs[STATE_KEYS[1]])
                    context=None;reason="model_abstained"
                    if decision.get("phase") in ("grasp","recover","observe","interact"):
                        self.phase=decision["phase"]
                else:
                    left_pixel=decision.get("left_pixel");right_pixel=decision.get("right_pixel");mono=False
                    if left_pixel is not None and right_pixel is not None:
                        left=(np.asarray(left_pixel,float)*256/192).tolist();right=(np.asarray(right_pixel,float)*256/192).tolist()
                        geo=triangulate(left,right);confidence=min(float(decision["confidence"]),max(0.,1.-geo["ray_gap_m"]/.08))
                        from xr1_stereo_consensus import check as check_stereo_consensus
                        second=map_decision(self.planner.call(decision_prompt,decision_images,keys))
                        stereo_consensus=check_stereo_consensus(decision,second,triangulate)
                        if stereo_consensus["status"]!="agree":raise ValueError("stereo_consensus_"+stereo_consensus.get("reason","unavailable"))
                        evidence={"source":"model_stereo","left":left_pixel,"right":right_pixel,"ray_gap_m":geo["ray_gap_m"],"part":decision["part"]}
                        from xr1_wrist_stereo_consistency import check as check_wrist
                        wrist_crosscheck=check_wrist(geo["xyz_base"],decision.get("wrist_pixel"),obs.get(CAMERAS["wrist"]+"_depth"),self.camera_clip,ee,obs[STATE_KEYS[1]])
                        if wrist_crosscheck.get("status") in ("agree","conflict"):
                            evidence_dir=self.directory/"depth_evidence";evidence_dir.mkdir(exist_ok=True);evidence_file=evidence_dir/("crosscheck_%06d_wrist.npz"%step)
                            with evidence_file.open("xb") as f:np.savez_compressed(f,rgb=np.asarray(obs[CAMERAS["wrist"]]),depth=np.asarray(obs[CAMERAS["wrist"]+"_depth"]))
                            wrist_crosscheck["evidence_file"]=str(evidence_file.relative_to(self.directory));wrist_crosscheck["evidence_sha256"]=hashlib.sha256(evidence_file.read_bytes()).hexdigest()
                        evidence["wrist_crosscheck"]=wrist_crosscheck
                        if wrist_crosscheck.get("status")=="conflict":raise ValueError("stereo_wrist_conflict")
                    elif (left_pixel is None)!=(right_pixel is None):
                        from xr1_single_view_depth import surface_from_depth
                        if self.camera_clip is None or float(decision["confidence"])<.6:raise ValueError("insufficient single-view evidence")
                        side="left" if left_pixel is not None else "right";pixel=left_pixel if left_pixel is not None else right_pixel
                        evidence_dir=self.directory/"depth_evidence";evidence_dir.mkdir(exist_ok=True)
                        evidence_file=evidence_dir/("depth_%06d_%s.npz"%(step,side))
                        with evidence_file.open("xb") as f:np.savez_compressed(f,rgb=np.asarray(obs[CAMERAS[side]]),depth=np.asarray(obs[CAMERAS[side]+"_depth"]))
                        file_sha=hashlib.sha256(evidence_file.read_bytes()).hexdigest()
                        evidence_meta={"step":step,"camera":side,"pixel_192":pixel,"clip_m":list(self.camera_clip),"npz_sha256":file_sha,"scope":"same-step policy RGB and extra depth, not object truth"}
                        with evidence_file.with_suffix(".json").open("x") as f:json.dump(evidence_meta,f,allow_nan=False)
                        try:
                            geo=surface_from_depth(side,pixel,obs[CAMERAS[side]+"_depth"],*self.camera_clip)
                        except ValueError as exc:
                            if str(exc)!="unreliable depth patch":raise
                            from xr1_local_depth_reselect import propose as local_propose
                            try:
                                local_depth_reselection=local_propose(side,pixel,obs[CAMERAS[side]],obs[CAMERAS[side]+"_depth"],self.camera_clip)
                            except ValueError as local_error:
                                if str(local_error)!="local_reselection_ambiguous_surfaces" or decision.get("wrist_pixel") is None:raise
                                from xr1_wrist_depth import project
                                wrist_pixel=decision["wrist_pixel"]
                                wrist_pixel_256=(np.asarray(wrist_pixel,dtype=float)*256/192).tolist()
                                prompt=("Task: "+self.instruction+". Review wrist pixel "+str(wrist_pixel_256)+" in the 256x256 image, origin top left. Is it on the intended "+str(decision["label"])+" "+str(decision["part"])+"? Return status verified, rejected or unknown and evidence. If exact point or identity is unclear, use unknown. Do not infer grasp or contact.")
                                wrist_review=self.planner.call(prompt,[(k,obs[CAMERAS[k]]) for k in ("left","right","wrist")],("status","evidence"))
                                if wrist_review.get("status")!="verified" or not isinstance(wrist_review.get("evidence"),str) or not wrist_review["evidence"].strip():raise ValueError("wrist_fallback_not_verified")
                                side="wrist";pixel=wrist_pixel;depth=obs[CAMERAS[side]+"_depth"]
                                geo=project(pixel,depth,*self.camera_clip,ee,obs[STATE_KEYS[1]],camera_offset_from_site_hand=[.05,0.,-.097],camera_quat_hand_xyzw=[.707107,.707107,0.,0.],fovy_deg=75.)
                                evidence_file=evidence_dir/("depth_%06d_wrist.npz"%step)
                                with evidence_file.open("xb") as f:np.savez_compressed(f,rgb=np.asarray(obs[CAMERAS[side]]),depth=np.asarray(depth))
                                file_sha=hashlib.sha256(evidence_file.read_bytes()).hexdigest()
                                evidence_meta={"step":step,"camera":side,"pixel_192":pixel,"clip_m":list(self.camera_clip),"npz_sha256":file_sha,"scope":"fallback wrist RGB and depth; not object truth"}
                                with evidence_file.with_suffix(".json").open("x") as f:json.dump(evidence_meta,f,allow_nan=False)
                                local_depth_reselection={"status":"ambiguous_external_wrist_fallback","review":wrist_review,"pixel_192":pixel,"pixel_256":(np.asarray(pixel)*256/192).tolist(),"geometry":geo}
                            if local_depth_reselection is None:raise ValueError("local_reselection_unavailable")
                            coords=local_depth_reselection["pixel_256"]
                            review_prompt=("Task: "+self.instruction+". In the unmarked "+side+" image at 256x256, review exact pixel x="+str(coords[0])+", y="+str(coords[1])+" from top left. The point was generated near a prior target. Can you independently verify it is on the intended "+str(decision["label"])+" "+str(decision["part"])+"? Return status verified, rejected or unknown and evidence. If exact pixel cannot be resolved or identity is unclear, use unknown. Do not infer grasp or contact.")
                            verdict=self.planner.call(review_prompt,[(k,obs[CAMERAS[k]]) for k in ("left","right","wrist")],("status","evidence"))
                            local_depth_reselection["review"]=verdict
                            if verdict.get("status")!="verified" or not isinstance(verdict.get("evidence"),str) or not verdict["evidence"].strip():raise ValueError("local_reselection_not_verified")
                            pixel=local_depth_reselection["pixel_192"];geo=local_depth_reselection["geometry"]
                        confidence=min(float(decision["confidence"]),.6);mono=True
                        evidence={"source":"model_wrist_depth_fallback" if side=="wrist" else "model_single_view_depth","camera":side,"pixel":pixel,"depth_m":geo["depth_m"],"depth_spread_m":geo["depth_spread_m"],"evidence_file":str(evidence_file.relative_to(self.directory)),"evidence_sha256":file_sha,"depth_sha256":hashlib.sha256(np.ascontiguousarray(obs[CAMERAS[side]+"_depth"]).tobytes()).hexdigest(),"rgb_sha256":hashlib.sha256(np.ascontiguousarray(obs[CAMERAS[side]]).tobytes()).hexdigest(),"clip_m":list(self.camera_clip),"part":decision["part"],"scope":geo["scope"]}
                    elif left_pixel is None and right_pixel is None and decision.get("wrist_pixel") is not None:
                        from xr1_wrist_depth import project
                        if self.camera_clip is None or float(decision["confidence"])<.6:raise ValueError("insufficient wrist evidence")
                        pixel=decision["wrist_pixel"];side="wrist";depth=obs[CAMERAS[side]+"_depth"]
                        geo=project(pixel,depth,*self.camera_clip,ee,obs[STATE_KEYS[1]],camera_offset_from_site_hand=[.05,0.,-.097],camera_quat_hand_xyzw=[.707107,.707107,0.,0.],fovy_deg=75.)
                        evidence_dir=self.directory/"depth_evidence";evidence_dir.mkdir(exist_ok=True);evidence_file=evidence_dir/("depth_%06d_wrist.npz"%step)
                        with evidence_file.open("xb") as f:np.savez_compressed(f,rgb=np.asarray(obs[CAMERAS[side]]),depth=np.asarray(depth))
                        file_sha=hashlib.sha256(evidence_file.read_bytes()).hexdigest();evidence_meta={"step":step,"camera":side,"pixel_192":pixel,"clip_m":list(self.camera_clip),"npz_sha256":file_sha,"scope":"same-step wrist RGB and extra depth; not object truth"}
                        with evidence_file.with_suffix(".json").open("x") as f:json.dump(evidence_meta,f,allow_nan=False)
                        confidence=min(float(decision["confidence"]),.6);mono=True
                        evidence={"source":"model_wrist_depth","camera":side,"pixel":pixel,"depth_m":geo["depth_m"],"depth_spread_m":geo["depth_spread_m"],"evidence_file":str(evidence_file.relative_to(self.directory)),"evidence_sha256":file_sha,"depth_sha256":hashlib.sha256(np.ascontiguousarray(depth).tobytes()).hexdigest(),"rgb_sha256":hashlib.sha256(np.ascontiguousarray(obs[CAMERAS[side]]).tobytes()).hexdigest(),"clip_m":list(self.camera_clip),"part":decision["part"],"scope":geo["scope"]}
                    else:raise ValueError("no visual target point")
                    if not 0<=confidence<=1:raise ValueError("invalid confidence")
                    local=np.asarray(geo["xyz_base"]);rot=Rotation.from_quat(quat);world=base+rot.apply(local);ee_world=base+rot.apply(ee)
                    if mono:
                        self.previous=None;self.follow_count=0
                        if side in ('left','right') and decision['target_id']=='grasp_object' and self.visual_follow and self.visual_follow.state is None:
                            self.visual_follow.seed(side,pixel,obs[CAMERAS[side]],obs[CAMERAS[side]+'_depth'],base,quat,ee,step)
                    else:
                        if decision['target_id']=='grasp_object':
                            from xr1_stereo_follow_seed import seed_if_consistent
                            evidence['stereo_follow_seed']=seed_if_consistent(self.visual_follow,geo['xyz_base'],{'left':left_pixel,'right':right_pixel},obs,CAMERAS,self.camera_clip,base,quat,ee,step,confidence,commanded_closed)
                        if decision["target_id"]=="grasp_object" and self.previous is not None and commanded_closed and width>=.014:
                            old_world,old_ee=self.previous;delta=ee_world-old_ee;objdelta=world-old_world
                            follows=np.linalg.norm(delta)>.015 and np.linalg.norm(objdelta-delta)<.04 and np.linalg.norm(world-ee_world)<.15
                            self.follow_count=self.follow_count+1 if follows else 0;self.grasp_confirmed=self.follow_count>=2
                        if decision["target_id"]=="grasp_object":self.previous=(world,ee_world)
                    frame_token=base_frame_token(base,quat)
                    self.memory.update(decision["target_id"],decision["label"],"base",local.tolist(),confidence,step,evidence,frame_token=frame_token)
                    if decision['phase']=='place' and self.grasp_confirmed:self.phase='place'
                    elif decision['phase'] in ('grasp','recover','observe','interact'):self.phase=decision['phase']
                    context,reason=admit(decision,self.memory,step,self.grasp_confirmed,current_frame_token=frame_token)
                    if context:
                        from xr1_visual_anchor import from_evidence
                        context['visual_anchor']=from_evidence(decision,evidence,step)
                        context['strength'] *= 20. if context['mode']=='G1' else 1.
                        context['requested_mode']=context['mode']
                        from xr1_tracked_reuse import may_store_approved_surface
                        if may_store_approved_surface(mono=mono, side=side if mono else None, stereo_seed=evidence.get('stereo_follow_seed'), target_id=decision['target_id'], phase=decision['phase'], closed=commanded_closed, tracker=self.visual_follow):
                            import copy
                            self.reusable_target={'observed_step':step,'guide':copy.deepcopy(context)}
                    else:context=None
            except (ValueError,TypeError,KeyError,IndexError,PlannerInfrastructureFailure,BudgetExhausted,TokenBudgetExhausted) as exc:
                context=None;error=repr(exc);reason='model_or_localization_failure'
        else:
            from xr1_tracked_reuse import reuse
            context,reason=reuse(self.reusable_target,visual_follow,ee,step,bool(commanded_closed),event,self.phase)
            if context is None and call_requested and not review_allocation['allowed']:
                reason=review_allocation['reason']
        from xr1_candidate_selective import assess as candidate_gate
        candidate_check=candidate_gate(context,candidate,ee,decision) if self.policy_feedback else {'status':'disabled','skip':False}
        if candidate_check.get('skip'):
            candidate_check=dict(candidate_check,skip=False,status='progress_is_not_a_default_policy_veto')
        if recovery['reobserve']:
            context=None;reason='reobserve_after_repeated_regression';self.reusable_target=None
        approach_gate=self.approach_only.assess(ee,base,quat,candidate,closed=bool(commanded_closed),holding=self.grasp_confirmed,phase=self.phase,context=context,decision=decision)
        self.last_approach_gate=approach_gate
        if context is not None and not approach_gate['allowed']:
            context=None;reason='approach_only_'+approach_gate['reason'];self.reusable_target=None
        waypoint_review=None
        if context is not None and self.policy_feedback:
            try:
                from xr1_waypoint_runtime import propose
                current_images={CAMERAS[k]:obs[CAMERAS[k]] for k in ("left","right","wrist")}
                context,waypoint_review=propose(self.planner,current_images,step,ee,context,self.instruction,candidate,previous_view=previous_waypoint_view,intervention_feedback=self.feedback.guided_recent(4) if self.use_feedback else None)
                reason="agent_waypoint_abstained" if context is None else "agent_waypoint_proposed"
            except (ValueError,TypeError,KeyError,IndexError,PlannerInfrastructureFailure,BudgetExhausted,TokenBudgetExhausted) as exc:
                context=None;reason="agent_waypoint_rejected";error=repr(exc)
        if context is not None:
            from xr1_approach_only import proposal_clear
            if not proposal_clear(context,ee,approach_gate):
                context=None;reason='approach_only_proposal_enters_standoff'
        if context is None:
            # A gate or waypoint rejection must not revive the rejected guide later.
            self.reusable_target=None
        self.relocalize_retry.observe(call, error)
        self.missing_surface_retry.observe(call, reason)
        if call:
            self.abstained_review_wrist=(step,np.asarray(obs[CAMERAS['wrist']]).copy()) if self.policy_feedback and self.use_feedback and reason=='model_abstained' else None
        self.pending_grasp_replan = bool(self.grasp_confirmed) != grasp_before_planning
        row={'post_guidance_reobserve':post_guidance_reobserve,'missing_surface_retry':missing_retry,'far_track_recovery':far_track,'tracking_loss_replan':tracking_loss,'abstain_track_seed':abstain_track_seed,'grasp_replan_pending':self.pending_grasp_replan,'grasp_evidence_changed':grasp_event,'relocalize_retry':retry,'wrist_crosscheck':wrist_crosscheck,'wrist_review':wrist_review,'waypoint_review':waypoint_review,'stereo_consensus':stereo_consensus,'local_depth_reselection':local_depth_reselection,'step':step,'time_ns':time.time_ns(),'candidate_check':candidate_check,'model_call':call,'decision':decision,'current_phase':self.phase,'grasp_confirmed':self.grasp_confirmed,'follow_count':self.follow_count,'visual_follow':visual_follow,'progress_feedback':progress_feedback,'feedback_recovery':recovery,'memory':self.memory.snapshot(step),'proprio':{'ee_base':ee.tolist(),'base_world':base.tolist(),'gripper_width':width,'command_closed':bool(commanded_closed)},'admission':reason,'veto_reason':decision.get('rationale') if isinstance(decision,dict) and decision.get('mode')=='none' else (waypoint_review or {}).get('evidence') if isinstance(waypoint_review,dict) and (waypoint_review or {}).get('status')=='model_abstained' else None,'target_source':((context or {}).get('entry') or {}).get('source'),'guide_context':context,'error':error}
        row['approach_gate']=approach_gate
        row.update(self._decision_age_telemetry())
        row['review_budget']=review_allocation
        row['review_requested']=bool(call_requested)
        with (self.directory/'decisions.jsonl').open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')
        self.last_decision={'model_call':call,'decision':decision,'admission':reason,'candidate_check':candidate_check,'error':error}
        self.chunks+=1
        return context
