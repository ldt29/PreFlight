# Observation-bound tool-derived waypoint proposal for online XR1 experiments.
import hashlib,json
import numpy as np
from xr1_agent_waypoint_condition import build

def observation_id(images,step):
 if type(step) is not int or step < 0:raise ValueError("invalid_step")
 h=hashlib.sha256(str(step).encode())
 for key in sorted(images):
  image=np.ascontiguousarray(images[key]);h.update(key.encode());h.update(str(image.shape).encode());h.update(str(image.dtype).encode());h.update(image.tobytes())
 return h.hexdigest()

def propose(planner,images,step,ee,context,instruction,candidate,previous_view=None,intervention_feedback=None):
 if not isinstance(context,dict) or not isinstance(context.get("entry"),dict):raise ValueError("missing_measured_target")
 entry=context["entry"];target=np.asarray(entry.get("center"),float);current=np.asarray(ee,float);act=np.asarray(candidate,float)
 if target.shape!=(3,) or current.shape!=(3,) or act.shape!=(16,12) or not all(np.isfinite(v).all() for v in (target,current,act)):raise ValueError("invalid_inputs")
 oid=observation_id(images,step)
 from xr1_candidate_resample import geometry
 nominal=[geometry(act,current,target,prefix=n) for n in (4,8,12,16)]
 nominal_prefix_end=(current+np.clip(act[:4,:3],-1.,1.).sum(axis=0)*(.05*.22019056029085984)).tolist()
 from xr1_candidate_prompt import prompt_candidate
 prompt=("You supervise a frozen VLA for the task: "+instruction+". A vision and geometry tool has estimated a visible target surface in robot base coordinates, meters: "+json.dumps(target.tolist())+". The estimate can be wrong. The current end-effector position in base meters is "+json.dumps(current.tolist())+". The unexecuted candidate has 16 steps and 12 normalized dimensions, rounded to four decimal places for display; its first three are EE commands, not world meters: "+json.dumps(prompt_candidate(act))+". Use the current camera views, estimate and task to propose cautious short positions only for the first noncontact approach. Every point and connecting segment must remain more than 0.15 m from the estimated target surface. Pre-contact, contact, operation, grasp, transfer and place use the native VLA candidate. The stand-off is a geometric proxy, not contact or clearance proof. For a visible surface interaction, a direction and motion may be proposed only when grounded in the current views and task; otherwise abstain. A waypoint is not evidence of contact or stage completion. Return JSON keys frame,waypoints,gripper,evidence: frame must be base; waypoints are 1 to 3 absolute [x,y,z] EE positions in base meters, each segment <=0.20m and total <=0.30m; gripper must be keep, preserve current orientation. Do not assume object identity, contact or a successful grasp. Use an empty waypoint list only with concrete evidence that the candidate is already on target, the target is not visible, or identity is contradicted; explain the evidence.")
 prompt += ("\nThe four-step candidate endpoint prior in base meters is "+json.dumps(nominal_prefix_end)+
            ". This is an approximate decoded command, not observed motion, object geometry, identity, contact or clearance. "
            "Use it as an adjustable starting point for a task-relevant proposal, and revise it when current visible evidence supports doing so. "
            "Never veto a proposal solely because an observation or memory is old.")
 prompt += ("\nNominal candidate distance to the estimated surface after prefixes 4, 8, 12 and 16: "+json.dumps(nominal)+". This is an approximate action proxy, not actual future motion, target identity, collision clearance, reachability or contact. Compare it with the images and task stage. Use the candidate endpoint as an adjustable prior and propose guidance by default only during the first noncontact approach outside the 0.15 m stand-off. A bare assertion that it is appropriate is not a veto.")
 prompt += ("\nDistinguish a noncontact approach from contact or stage completion: contact is not expected to be observed before an approach. You may consider a cautious noncontact approach only when the current views support the physical target identity and direction . Do not infer a grasp, contact, clearance, reachability or task success; downstream checks still govern execution. Report observable evidence and target source; the host retains identity, grasp, frame, provenance and displacement checks.")
 from xr1_visual_anchor import current as current_anchor
 anchor=current_anchor(context.get("visual_anchor"),step)
 if anchor is not None:
  prompt += "\nA same-observation model localization hypothesis (pixels in the corresponding 256x256 input image; not verified identity or contact): "+json.dumps(anchor)+". Camera labels: left=video.robot0_agentview_left, right=video.robot0_agentview_right, wrist=video.robot0_eye_in_hand. Check the indicated surface against the current images, and abstain if it is unclear."
 if intervention_feedback is not None:
  if not isinstance(intervention_feedback,list) or len(intervention_feedback)>4:raise ValueError("invalid_intervention_feedback")
  # Only explicit observation-derived fields; candidate/action tensors and
  # evaluator values are never copied into the model prompt.
  brief=[]
  for item in intervention_feedback:
   if not isinstance(item,dict):raise ValueError("invalid_intervention_feedback")
   guide=item.get("guide") or {}; observed=item.get("next_observation") or {}
   from xr1_command_progress import summarize as summarize_command_progress
   brief.append({"commanded_waypoints_m":guide.get("waypoints_m"),
                 "observed_command_progress":summarize_command_progress(item),
                 "observation_confidence":observed.get("confidence")})
  prompt += ("\nRecent intervention commands and later observed robot progress, in order: "+json.dumps(brief,allow_nan=False)+
             ". Commands are not observations, and these summaries do not prove contact, target identity, causality or success. "
             "Compare them with the current images, task and candidate; choose the next short guidance proposal for the current stage, "
             "including a different target or direction when supported. A short distance to the commanded waypoint is only robot motion, not proof of contact or completion. Reassess the visible task stage rather than repeatedly proposing the same local approach solely because the surface remains visible.")
 review_images=[(k,images[k]) for k in sorted(images)]
 if previous_view is not None:
  earlier_step,earlier_wrist=previous_view
  if type(earlier_step) is not int or not 0<=earlier_step<step:raise ValueError("invalid_previous_observation")
  image=np.asarray(earlier_wrist)
  if image.shape!=(256,256,3) or image.dtype!=np.uint8:raise ValueError("invalid_previous_image")
  prompt += "\nThe extra earlier_wrist image is the immediately previous policy observation at step "+str(earlier_step)+", before the current observation at step "+str(step)+". Compare observable changes and distinguish them from unexecuted candidate predictions. The camera may have moved; neither temporal similarity nor change proves identity, contact, holding, clearance or success. Abstain if the current evidence is insufficient."
  review_images.append(("earlier_wrist",image))
 if anchor is not None:
  from xr1_visual_anchor import marked_images
  marked=marked_images(images,anchor)
  if marked:
   prompt += "\nAdditional anchor_ views mark the same-observation pixel hypothesis with a magenta ring; the center remains visible. The anchor_crop_ view magnifies the same image pixels and provides no new or independent evidence. Compare with the unmarked views. The ring proves neither target identity nor contact."
   review_images.extend(marked)
 proposal=planner.call(prompt,review_images,("frame","waypoints","gripper","evidence"))
 if not isinstance(proposal.get("evidence"),str) or not proposal["evidence"].strip():raise ValueError("missing_evidence")
 if proposal.get("frame")=="base" and proposal.get("gripper")=="keep" and proposal.get("waypoints")==[]:
  return None,{"status":"model_abstained","evidence":proposal["evidence"],"observation_id":oid,"candidate_nominal":nominal}
 _,metadata=build(proposal,current,observation_id=oid,current_observation_id=oid)
 strength=float(context.get("strength",0));confidence=float(entry.get("confidence",0))
 if not 0.<strength<=20. or not 0.<=confidence<=1.:raise ValueError("invalid_strength")
 return {"kind":"agent_waypoints","proposal":proposal,"observation_id":oid,"strength":strength,"confidence":confidence,"entry":entry},{"surface_target":target.tolist(),"surface_evidence":entry.get("source"),"proposal_checks":metadata,"candidate_nominal":nominal}
