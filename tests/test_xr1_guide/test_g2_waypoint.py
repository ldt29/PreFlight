import torch
from g2_waypoint import waypoint_condition,plausible_target
from xr1_ee_decoder import decode_ee_path

def test_self_waypoint_is_exact_bypass():
 native=torch.randn(1,16,60);start=torch.tensor([[.2,.1,.5]]);target=decode_ee_path(native,start,0.,1.,.22019056029085984)[...,-1,:];c,meta=waypoint_condition(native,start,target);assert c is None and meta['reason']=='self_waypoint'

def test_mask_and_offset_preserve_native_structure():
 native=torch.randn(1,16,60);start=torch.tensor([[.2,.1,.5]]);end=decode_ee_path(native,start,0.,1.,.22019056029085984)[...,-1,:];c,meta=waypoint_condition(native,start,end+torch.tensor([[.1,-.2,.3]]));delta=c.values-native
 assert torch.all(c.mask[...,:3]) and not torch.any(c.mask[...,3:]);assert torch.all(delta[...,3:]==0);assert float(delta.abs().max())<=.050001;assert torch.allclose(delta[...,:3],delta[...,:3][:,:1,:].expand_as(delta[...,:3]),atol=1e-6)

def test_robot_body_exclusion():
 assert not plausible_target({'center':[.01,-.01,.6]});assert plausible_target({'center':[.4,0,.6]})
