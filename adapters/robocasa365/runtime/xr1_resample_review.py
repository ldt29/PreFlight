"""Ask the agent to review the selected unexecuted alternative in the same observation."""
import json
import numpy as np
from planner import PlannerInfrastructureFailure,BudgetExhausted,TokenBudgetExhausted

def review(planner,obs,cameras,instruction,ee,original,alternative,waypoints,chosen_seed):
 out={"accepted":False,"reason":"unavailable","scope":"review of a nominal unexecuted candidate; not future-contact, collision or task-success proof"}
 if planner is None or planner.attempt_count>=planner.max_calls:return out
 try:
  from xr1_candidate_overlay import overlay
  orig=np.asarray(original,float);alt=np.asarray(alternative,float);ee=np.asarray(ee,float)
  if orig.shape!=(16,12) or alt.shape!=(16,12) or ee.shape!=(3,) or not all(np.isfinite(v).all() for v in (orig,alt,ee)):raise ValueError("invalid_review_input")
  images=[(side,obs[cameras[side]]) for side in ("left","right","wrist")]
  for side in ("left","right"):
   for label,action in (("original",orig),("alternative",alt)):
    view,_=overlay(obs[cameras[side]],action,ee,side,indices=(0,1,2,3),waypoint=waypoints[-1]);images.append((side+"_"+label+"_preview",view))
  prompt=("You supervise a frozen VLA for the task: "+instruction+". You previously proposed these base-frame waypoint hypotheses in meters: "+json.dumps(waypoints)+". "
    "A tool has resampled and nominally ranked an unexecuted alternative; it has not been run. "
    "Inspect the current three views and the original/alternative projected end-effector previews. "
    "The red dots show approximate projected end-effector positions for steps 1 to 4, the execution horizon if guidance is active; the cyan cross shows the agent waypoint, which may be outside the image. These are approximate model projections, not actual future motion, collision, contact or object truth. "
    "The candidate arrays are 16 steps x 12 normalized dimensions, not world meters. Original candidate: "+json.dumps(orig.tolist())+
    ". Alternative candidate: "+json.dumps(alt.tolist())+". Alternative seed: "+str(int(chosen_seed))+
    ". Accept the alternative only if the current images and your previously proposed waypoint make it appropriate; "
    "reject if uncertain or if it creates a conflict with the task, gripper state, or visible obstacles. "
    "Return JSON keys decision and rationale; decision must be exactly accept or reject.")
  result=planner.call(prompt,images,("decision","rationale"))
  if not isinstance(result,dict) or result.get("decision") not in ("accept","reject") or not isinstance(result.get("rationale"),str) or not result["rationale"].strip():raise ValueError("invalid_review")
  out.update(accepted=result["decision"]=="accept",reason=result["decision"],rationale=result["rationale"])
 except (ValueError,TypeError,KeyError,IndexError,PlannerInfrastructureFailure,BudgetExhausted,TokenBudgetExhausted) as exc:
  out["reason"]="review_failed";out["error"]=repr(exc)
 return out
