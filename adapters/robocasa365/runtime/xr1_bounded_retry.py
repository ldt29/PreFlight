"""Same-seed bounded strength search for lower nominal waypoint cost."""
import math
import torch
from guide_conditioning import cost
from preflight import select_sampling

def infer(guided, inputs, seed, condition, native, strength, confidence, bound=.1, execution_horizon=16, max_strength=None):
 if type(execution_horizon) is not int or not 1<=execution_horizon<=16:raise ValueError("invalid_execution_horizon")
 search_metadata={}
 if max_strength is not None:
  if type(max_strength) not in (int,float) or not math.isfinite(max_strength) or max_strength<=0:raise ValueError('invalid_search_strength_ceiling')
  if not math.isfinite(strength) or strength<0:raise ValueError('invalid_search_requested_strength')
  search_metadata={'search_requested_strength':strength,'search_max_strength':max_strength,'search_initial_strength':min(strength,max_strength)}
  strength=min(strength,max_strength)
 if strength == 0:
  guided.last_guidance={'mode':'G1','confidence':confidence,'c0':.1,'confidence_factor':None,'active':False}
  return select_sampling(native, strength, lambda: None), {'backtrack_attempts':[], 'selected_strength':0., 'max_action_delta':0., 'selected_nominal_cost':None, 'native_nominal_cost':None, 'selected_guidance':False,**search_metadata}
 attempts=[]
 def sample(scale):
  out=select_sampling(native,strength*scale,lambda: guided.infer(inputs,seed,condition,mode="G1",strength=strength*scale,confidence=confidence,c0=.1))
  delta=(out.actions.float()-native.actions.float()).abs()
  valid=bool(torch.isfinite(out.actions).all() and torch.isfinite(delta).all())
  maximum=float(delta.max().item()) if valid else None
  discrete_match=bool(valid and torch.equal(out.actions[..., :execution_horizon,6]>=.5,native.actions[..., :execution_horizon,6]>=.5) and torch.equal(out.actions[..., :execution_horizon,11]>=.5,native.actions[..., :execution_horizon,11]>=.5))
  feasible=valid and maximum<=bound and discrete_match
  objective=float(cost(out.actions.float(),condition).item()) if feasible else None
  if objective is not None and not math.isfinite(objective):feasible=False;objective=None
  attempt={"scale":scale,"max_action_delta":maximum,"finite":valid,"discrete_match":discrete_match,"nominal_cost":objective}
  if max_strength is not None:attempt['absolute_strength']=strength*scale
  attempts.append(attempt)
  return out,feasible,maximum,objective
 best=None;upper=None
 for scale in (1.,.5,.25,.125,.0625):
  out,ok,maximum,obj=sample(scale)
  if ok:
   best=(out,scale,maximum,obj);break
  upper=scale
 if best is None:raise ValueError("waypoint_action_delta_guard_all_attempts")
 low=best[1]
 if upper is None:
  for scale in (2.,4.,8.):
   if max_strength is not None and strength*scale>max_strength:break
   out,ok,maximum,obj=sample(scale)
   if not ok:upper=scale;break
   low=scale
   if obj<best[3]:best=(out,scale,maximum,obj)
 if upper is not None:
  for _ in range(2):
   mid=(low+upper)/2
   out,ok,maximum,obj=sample(mid)
   if ok:
    low=mid
    if obj<best[3]:best=(out,mid,maximum,obj)
   else:upper=mid
 out,scale,maximum,obj=best
 native_cost=float(cost(native.actions.float(),condition).item())
 if not math.isfinite(native_cost):raise ValueError("invalid_native_nominal_cost")
 # Compare the selected waypoint cost to holding the current nominal EE pose.
 # This is a nominal command-path check, not proof of actual motion or clearance.
 stationary=native.actions.float().clone();stationary[..., :3]=0.
 stationary_cost=float(cost(stationary,condition).item())
 if not math.isfinite(stationary_cost):raise ValueError("invalid_stationary_nominal_cost")
 if obj>=native_cost or obj>=stationary_cost:
  return native,{"backtrack_attempts":attempts,"selected_strength":0.,"max_action_delta":0.,"selected_nominal_cost":native_cost,"native_nominal_cost":native_cost,"stationary_nominal_cost":stationary_cost,"selected_guidance":False,**search_metadata}
 return out,{"backtrack_attempts":attempts,"selected_strength":strength*scale,"max_action_delta":maximum,"selected_nominal_cost":obj,"native_nominal_cost":native_cost,"stationary_nominal_cost":stationary_cost,"selected_guidance":True,**search_metadata}
