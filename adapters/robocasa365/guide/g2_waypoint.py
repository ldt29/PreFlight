"""Build a bounded waypoint inpainting condition around the native XR1 chunk."""
import torch
from guide_conditioning import Condition
from xr1_ee_decoder import decode_ee_path

def waypoint_condition(native, start, target, gain=.22019056029085984, max_delta=.05, atol=1e-6):
 if native.shape[-1]<12 or native.shape[-2]<1:raise ValueError('invalid native XR1 action chunk')
 start=torch.as_tensor(start,device=native.device,dtype=torch.float32);target=torch.as_tensor(target,device=native.device,dtype=torch.float32)
 if start.shape[-1]!=3 or target.shape[-1]!=3 or not torch.isfinite(start).all() or not torch.isfinite(target).all():raise ValueError('invalid waypoint or proprio')
 endpoint=decode_ee_path(native.float(),start,0.,1.,gain)[...,-1,:];delta=target-endpoint
 if torch.max(torch.abs(delta)).item()<=atol:return None,{'reason':'self_waypoint','native_endpoint':endpoint.detach().cpu().tolist(),'offset':0.0}
 offset=(delta/(.05*float(gain)*native.shape[-2])).clamp(-max_delta,max_delta);mask=torch.zeros_like(native,dtype=torch.bool);mask[...,:3]=True;values=native.detach().clone();values[...,:3]+=offset.unsqueeze(-2).to(values.dtype)
 return Condition(mask=mask,values=values),{'reason':'bounded_native_residual','native_endpoint':endpoint.detach().cpu().tolist(),'max_action_offset':float(offset.abs().max().item())}

def plausible_target(entry,min_base_radius=.15):
 """Reject DEV-observed robot-body cylinder; not an object-identity classifier."""
 c=torch.as_tensor(entry['center'],dtype=torch.float32)
 return bool(c.shape==(3,) and torch.isfinite(c).all() and torch.linalg.vector_norm(c[:2])>=min_base_radius)
