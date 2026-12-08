import torch
from types import SimpleNamespace
from guide_conditioning import Condition,effective_strength
from guided_xr1 import GuidedXR1
from isolated_xr1 import IsolatedXR1

class FakeXR1:
    def dit_forward(self,noisy_action,t,action_mask,**kwargs): return .05*noisy_action
    @torch.no_grad()
    def __call__(self,state,action_mask,num_steps=5):
        x=torch.randn_like(action_mask)
        for i in range(num_steps):
            t=torch.ones((x.shape[0],1,1))*i/num_steps
            x=x+self.dit_forward(noisy_action=x,t=t,action_mask=action_mask)*(1./num_steps)
        return SimpleNamespace(actions=x)

def test_full_loop_seeded_bypass_and_rng():
    m=FakeXR1();inputs={'state':torch.zeros(1,1,3),'action_mask':torch.ones(1,4,3)};orig=m.dit_forward
    torch.manual_seed(123);before=torch.get_rng_state().clone()
    a=IsolatedXR1(m).infer(inputs,42).actions
    for cond,strength in [(None,1.),(Condition(),0.)]:
        b=GuidedXR1(m).infer(inputs,42,cond=cond,strength=strength).actions
        assert torch.equal(a,b)
    assert torch.equal(before,torch.get_rng_state()) and m.dit_forward==orig

def test_full_loop_g1_and_g2():
    m=FakeXR1();p=GuidedXR1(m);inputs={'state':torch.zeros(1,1,3),'action_mask':torch.ones(1,4,3)}
    base=p.infer(inputs,42).actions
    g1=p.infer(inputs,42,Condition(target=[0,0,0],path=lambda x:x),strength=1.,confidence=1.).actions
    assert torch.linalg.vector_norm(g1[0,-1]) < torch.linalg.vector_norm(base[0,-1])
    mask=torch.zeros_like(base,dtype=torch.bool);mask[:,-1]=True
    target=torch.ones_like(base)*.2
    out=p.infer(inputs,42,Condition(mask=mask,values=target),mode='G2',strength=1.,confidence=1.).actions
    assert torch.allclose(out[mask],target[mask],atol=1e-6)

def test_rejects_inactive_mask_and_restores_hook():
    m=FakeXR1();orig=m.dit_forward;inputs={'state':torch.zeros(1,1,3),'action_mask':torch.zeros(1,4,3)}
    try:GuidedXR1(m).infer(inputs,42,Condition(mask=torch.ones(1,4,3,dtype=torch.bool),values=torch.zeros(1,4,3)),mode='G2',strength=1.,confidence=1.)
    except ValueError:pass
    else:raise AssertionError('inactive mask accepted')
    assert m.dit_forward==orig

def test_v2_soft_confidence():
    assert effective_strength(2.,.2,.4)==0
    assert abs(effective_strength(2.,.7,.4)-1.)<1e-6
    assert effective_strength(2.,1.,.4)==2.
    m=FakeXR1();p=GuidedXR1(m);inputs={'state':torch.zeros(1,1,3),'action_mask':torch.ones(1,4,3)}
    base=p.infer(inputs,42).actions
    same=p.infer(inputs,42,Condition(),strength=1.,confidence=.3,c0=.4).actions
    assert torch.equal(base,same) and not p.last_guidance['active']

def test_g2_soft_strength_changes_projection():
    m=FakeXR1();p=GuidedXR1(m);inputs={'state':torch.zeros(1,1,3),'action_mask':torch.ones(1,4,3)}
    mask=torch.zeros(1,4,3,dtype=torch.bool);mask[:,-1]=True;cond=Condition(mask=mask,values=torch.zeros(1,4,3))
    base=p.infer(inputs,42).actions
    soft=p.infer(inputs,42,cond,mode='G2',strength=1.,confidence=.5,c0=0.).actions
    full=p.infer(inputs,42,cond,mode='G2',strength=1.,confidence=1.,c0=0.).actions
    assert torch.linalg.vector_norm(full[mask]) < torch.linalg.vector_norm(soft[mask]) < torch.linalg.vector_norm(base[mask])
