"""Nominal target checks and ranking; no proposed candidate is executed here."""
import math
import numpy as np

def geometry(action,start,target,*,prefix=4,gain=.22019056029085984,delta_bound=.1):
 a=np.asarray(action,float);s=np.asarray(start,float);t=np.asarray(target,float)
 if a.shape!=(16,12) or s.shape!=(3,) or t.shape!=(3,) or not all(np.isfinite(x).all() for x in (a,s,t)):raise ValueError("invalid geometry")
 if type(prefix) is not int or not 1<=prefix<=16 or not 0<float(gain)<=1 or not 0<float(delta_bound)<=1:raise ValueError("invalid bound")
 end=s+np.clip(a[:prefix,:3],-1.,1.).sum(0)*(.05*gain)
 initial=float(np.linalg.norm(s-t));nominal=float(np.linalg.norm(end-t));radius=prefix*.05*gain*delta_bound
 lower=float(np.linalg.norm(np.maximum(np.abs(end-t)-radius,0.)))
 return {"initial_distance_m":initial,"nominal_distance_m":nominal,"optimistic_lower_distance_m":lower,"rerank_needed":bool(lower>initial),"prefix":prefix,"bound":delta_bound,"scope":"nominal point geometry only, not collision, reachability, object truth or actual future motion"}

def rank(candidates,start,target,*,waypoints=None,prefix=4,gain=.22019056029085984,delta_bound=.1):
 if not isinstance(candidates,list) or not candidates:raise ValueError("no candidates")
 points=np.asarray([target] if waypoints is None else waypoints,float)
 if points.ndim!=2 or points.shape[1:]!=(3,) or not 1<=len(points)<=min(prefix,3) or not np.isfinite(points).all() or not np.allclose(points[-1],target):raise ValueError("invalid waypoint geometry")
 indices=np.linspace(0,prefix-1,len(points)+1,dtype=int)[1:]
 values=[geometry(x,start,target,prefix=prefix,gain=gain,delta_bound=delta_bound) for x in candidates]
 for action,value in zip(candidates,values):
  path=np.asarray(start,float)+np.cumsum(np.clip(np.asarray(action,float)[:prefix,:3],-1.,1.),axis=0)*(.05*gain)
  value["nominal_waypoint_cost"]=float(np.square(path[indices]-points).sum())
  value["waypoint_indices"]=indices.tolist()
 best=min(range(len(values)),key=lambda i:values[i]["nominal_waypoint_cost"])
 return best,values

def compatible(original,alternative,*,prefix=4,other_delta_bound=.1):
 """Prevent incidental change to gripper, orientation or base commands."""
 try:
  a=np.asarray(original,float);b=np.asarray(alternative,float)
  if a.shape!=(16,12) or b.shape!=a.shape or not np.isfinite(a).all() or not np.isfinite(b).all() or type(prefix) is not int or not 1<=prefix<=16:raise ValueError("invalid_action")
  other=np.arange(3,12);delta=float(np.max(np.abs(a[:prefix,other]-b[:prefix,other])))
  if not np.array_equal(a[:prefix,6]>=.5,b[:prefix,6]>=.5):return {"compatible":False,"reason":"gripper_command_changed","other_max_delta":delta}
  if not np.array_equal(a[:prefix,11]>=.5,b[:prefix,11]>=.5):return {"compatible":False,"reason":"base_mode_changed","other_max_delta":delta}
  if not math.isfinite(delta) or delta>other_delta_bound:return {"compatible":False,"reason":"other_action_delta","other_max_delta":delta}
  return {"compatible":True,"reason":"within_nonxyz_bound","other_max_delta":delta}
 except (TypeError,ValueError,IndexError):
  return {"compatible":False,"reason":"invalid_action","other_max_delta":None}

def capture_inputs(directory,step,states,videos,instruction,frame_indices,seed):
 """Save exact policy-visible histories when resampling, never private simulator state."""
 import hashlib
 from pathlib import Path
 if type(step) is not int or step<0 or not isinstance(instruction,str):raise ValueError("invalid input metadata")
 s=np.asarray(states);payload={"state_history":s,"instruction":np.asarray(instruction),"frame_indices":np.asarray(frame_indices,dtype=np.int64),"initial_seed":np.asarray(seed,dtype=np.int64)}
 if s.dtype.kind not in "fiu" or not np.isfinite(s).all() or not isinstance(videos,dict) or not videos:raise ValueError("invalid state history")
 for key,value in videos.items():
  if not isinstance(key,str) or not key.startswith("video."):raise ValueError("invalid camera name")
  a=np.asarray(value)
  if a.dtype.kind not in "fiu" or not np.isfinite(a).all():raise ValueError("invalid image history")
  payload[key]=a
 directory=Path(directory);directory.mkdir(exist_ok=True)
 path=directory/("input_%06d.npz"%step)
 with path.open("xb") as f:np.savez_compressed(f,**payload)
 return {"file":path.name,"sha256":hashlib.sha256(path.read_bytes()).hexdigest(),"scope":"exact policy-visible state and RGB histories, no private simulator state"}
