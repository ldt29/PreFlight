"""Serial opt-in hook for the public MiBoT forward-time Euler sampler.

Matches the public model's dit_forward(noisy_action, t, ...) call and its
forward(num_steps=5) loop. The Train revision must be verified separately.
"""
from threading import Lock
import torch
from isolated_xr1 import IsolatedXR1
from xr1_adapter import conditioned_flow_step
from guide_conditioning import effective_strength

class GuidedXR1:
    def __init__(self, model):
        self.model=model
        self.isolated=IsolatedXR1(model)
        self.lock=Lock()
        self.last_guidance=None

    def infer(self, inputs, seed, cond=None, mode='G1', strength=0., confidence=None, c0=0.):
        if mode not in ('G1','G2','G1+G2'):raise ValueError('invalid mode')
        factor=effective_strength(1.,0. if confidence is None else confidence,c0) if cond is not None else 0.
        if callable(strength):
            original_strength=strength
            strength=(lambda t:factor*original_strength(t)) if factor else 0.
        else:strength=float(strength)*factor
        self.last_guidance={'mode':mode,'confidence':confidence,'c0':float(c0),'confidence_factor':factor,'active':bool(cond is not None and (callable(strength) or strength!=0.))}
        if cond is None or strength==0:
            with self.lock:return self.isolated.infer(inputs,seed)
        steps=int(inputs.get('num_steps',5))
        if steps<1:raise ValueError('num_steps must be positive')
        model=self.model
        with self.lock:
            original=model.dit_forward;noise=None;count=0
            def hook(*args,**kwargs):
                nonlocal noise,count
                x=kwargs.get('noisy_action',args[0] if len(args)>0 else None)
                t=kwargs.get('t',args[1] if len(args)>1 else None)
                if x is None or t is None:raise RuntimeError('unexpected XR1 DiT signature')
                if noise is None:noise=x.clone()
                expected=count/steps
                if not torch.allclose(t,torch.full_like(t,expected),atol=1e-5,rtol=0):raise RuntimeError('unexpected XR1 time schedule')
                count+=1
                v=original(*args,**kwargs)
                if 'G2' in mode:
                    action_mask=kwargs.get('action_mask',args[2] if len(args)>2 else None)
                    mask=torch.as_tensor(cond.mask,device=x.device,dtype=torch.bool)
                    if action_mask is None or torch.any(mask & ~action_mask.bool()):raise ValueError('G2 mask includes inactive action dimensions')
                scalar_t=t.reshape(-1)[0]
                dt=torch.as_tensor(1./steps,device=x.device,dtype=x.dtype)
                weight=strength(scalar_t) if callable(strength) else strength
                return conditioned_flow_step(x,v,scalar_t,dt,noise,cond,weight,mode,noise_at_one=False)
            model.dit_forward=hook
            try:
                out=self.isolated.infer(inputs,seed)
                if count!=steps:raise RuntimeError('unexpected XR1 denoising step count')
                return out
            finally:model.dit_forward=original
