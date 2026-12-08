"""RoboCasa v1.4 typed clean-proposal G1, not a motion/contact predictor.

Independent adaptation of OmniGuide/OpenPI663f1cb2 clean extrapolation and
action-gradient clipping, and VLS b6e87edc late guidance/strength decay.
See V14_BORROWED_BASIS.md. No upstream source is copied. XR1's native flow
time is noise=0, clean=1; minimize positive cost with a negative action step.
"""
import copy
import math
from threading import Lock
import numpy as np
import torch
from xr1_ee_decoder import decode_ee_path
from xr1_g1_point_tool import action_ref

PROFILE = 'robocasa_v14_clean_comparison_041'
GAIN = .22019056029085984


def positive(value, name, maximum):
    value = float(value)
    if not math.isfinite(value) or not 0 < value <= maximum:
        raise ValueError(name)
    return value


class Objective:
    """A checked public point or rank-weighted nominal XYZ trajectory cost."""
    def __init__(self, start, target, mode):
        self.start = start.detach().float()
        self.target = torch.as_tensor(target, device=start.device, dtype=torch.float32)
        self.mode = mode
        shape = (3,) if mode == 'absolute_point' else (16, 3)
        if mode not in ('absolute_point', 'comparison', 'relative_candidate_edit') or tuple(self.target.shape) != shape:
            raise ValueError('v14 objective shape/mode')
        if self.start.shape != (1, 3) or not torch.isfinite(self.target).all() or not torch.isfinite(self.start).all():
            raise ValueError('v14 nonfinite geometry')

    def path(self, clean):
        return decode_ee_path(clean.float(), self.start, 0., 1., GAIN)

    def __call__(self, clean):
        path = self.path(clean)
        if self.mode == 'absolute_point':
            return 4. * (path[..., -1, :] - self.target).square().sum()
        # Equal trajectory weighting, not a task-specific waypoint policy.
        return 4. * (path - self.target).square().sum(-1).mean()


class CleanKernel:
    def __init__(self, objective, strength, *, late_start=.4, gradient_clip=.25, step_clip=.02):
        self.objective = objective
        self.strength = positive(strength, 'v14 strength', 20.)
        self.late_start = float(late_start)
        if not math.isfinite(self.late_start) or not 0 <= self.late_start < 1:
            raise ValueError('late start')
        self.gradient_clip = positive(gradient_clip, 'gradient clip', .25)
        self.step_clip = positive(step_clip, 'step clip', .02)
        self.baseline = None
        self.receipts = []

    def velocity(self, x, velocity, t, dt):
        now, interval = float(t), float(dt)
        if not math.isfinite(now) or not 0 <= now < 1 or not math.isfinite(interval) or interval <= 0:
            raise ValueError('v14 native time convention')
        if now + 1e-6 < self.late_start:
            self.receipts.append({'time': now, 'active': False, 'reason': 'early_native_step'})
            return velocity
        with torch.inference_mode(False), torch.enable_grad():
            clean = (x.float() + (1. - now) * velocity.float()).detach().clone().requires_grad_(True)
            value = self.objective(clean)
            if not torch.isfinite(value):
                raise ValueError('v14 nonfinite objective')
            gradient, = torch.autograd.grad(value, clean)
        # Only translational channels and only after the first consumed action.
        gradient[..., 0, :] = 0
        gradient[..., 3:] = 0
        if not torch.isfinite(gradient).all():
            raise ValueError('v14 nonfinite gradient')
        norm = torch.linalg.vector_norm(gradient, dim=-1, keepdim=True)
        gradient = gradient * (self.gradient_clip / norm.clamp_min(1e-12)).clamp(max=1.)
        current = float(value.detach())
        if self.baseline is None:
            self.baseline = current
        # VLS-inspired bounded progress decay; positive distance handles zero
        # baseline explicitly, without copying its negative-reward ratio.
        ratio = current / max(self.baseline, 1e-12)
        adaptive = max(.25, min(1., ratio))
        step = -interval * self.strength * adaptive * gradient
        step_norm = torch.linalg.vector_norm(step, dim=-1, keepdim=True)
        step = step * (self.step_clip / step_norm.clamp_min(1e-12)).clamp(max=1.)
        self.receipts.append({'time': now, 'active': True, 'clean_cost': current,
                              'effective_strength': self.strength * adaptive,
                              'max_gradient_norm': float(torch.linalg.vector_norm(gradient, dim=-1).max()),
                              'max_action_step_norm': float(torch.linalg.vector_norm(step, dim=-1).max())})
        return velocity + (step / interval).to(velocity.dtype)


class Sampler:
    """Serialized XR1 hook. Caller injects its parity-qualified native adapter."""
    def __init__(self, model, isolated):
        self.model, self.isolated = model, isolated
        self.lock = Lock()

    def infer(self, inputs, seed, native, context, observation_id):
        strength = float(context.get('strength', 0.))
        if not math.isfinite(strength) or not 0 <= strength <= 20:
            raise ValueError('v14 strength')
        receipt = {'profile': PROFILE, 'mode': context.get('mode'), 'requested_strength': strength,
                   'active': False, 'verification_required': True}
        # Exact object return, no validation, draws, hooks or candidate queries.
        if strength == 0:
            return native, dict(receipt, reason='native_zero_bypass', verification_required=False)
        a = native.actions.detach()
        if a.ndim != 3 or a.shape[:2] != (1, 16) or a.shape[-1] < 12 or not torch.isfinite(a).all():
            raise ValueError('v14 native shape')
        if not observation_id or context.get('observation_id') != observation_id:
            raise ValueError('v14 observation mismatch')
        if context.get('candidate_ref') != action_ref(a[0, :, :12].float().cpu().numpy()):
            raise ValueError('v14 candidate mismatch')
        if context.get('frame') != 'base' or context.get('phase') != 'approach' or not context.get('target_ref'):
            raise ValueError('v14 provenance/frame/phase')
        confidence = float(context.get('confidence', 0.))
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('v14 confidence')
        if confidence <= .6:
            return native, dict(receipt, reason='confidence_gate')
        if context.get('all_equivalent'):
            return native, dict(receipt, reason='all_equivalent')
        objective = Objective(inputs['state'][..., -1, :3], context['target_base_m'], context['mode'])
        kernel = CleanKernel(objective, strength * (confidence - .6) / .4)
        steps = int(inputs.get('num_steps', 5))
        if steps != 5:
            raise ValueError('v14 registered native five-step profile')
        with self.lock:
            original = self.model.dit_forward
            count = 0
            def hook(*args, **kwargs):
                nonlocal count
                x = kwargs.get('noisy_action', args[0] if args else None)
                t = kwargs.get('t', args[1] if len(args) > 1 else None)
                if x is None or t is None or t.numel() != 1:
                    raise ValueError('v14 DiT signature')
                now = float(t.reshape(-1)[0])
                if not torch.allclose(t, torch.full_like(t, count / steps), atol=1e-5, rtol=0):
                    raise ValueError('v14 native schedule mismatch')
                count += 1
                return kernel.velocity(x, original(*args, **kwargs), now, 1. / steps)
            self.model.dit_forward = hook
            try:
                output = self.isolated.infer(inputs, int(seed))
                if count != steps:
                    raise ValueError('v14 denoising count')
            finally:
                self.model.dit_forward = original
        selected = output.actions.detach().clone()
        selected[..., 0, :] = a[..., 0, :]
        selected[..., 3:] = a[..., 3:]
        finite = bool(torch.isfinite(selected).all())
        before = float(objective(a.float()))
        after = float(objective(selected.float())) if finite else math.inf
        delta = float((selected.float() - a.float()).abs().max()) if finite else math.inf
        shift = float(torch.linalg.vector_norm(objective.path(selected)-objective.path(a), dim=-1).max()) if finite else math.inf
        valid = finite and math.isfinite(after) and after < before and delta <= .1 and shift <= .03
        result = copy.copy(output)
        result.actions = selected if valid else a
        # This is a proposal only. Public reviewer + existing host safety checks
        # must approve before execution; nominal cost is not a verifier.
        return result, dict(receipt, active=valid, reason='proposal_requires_verification' if valid else 'bound_or_cost_reject',
                            nominal_cost_before=before, nominal_cost_after=after if math.isfinite(after) else None,
                            nominal_max_path_shift_m=shift if math.isfinite(shift) else None,
                            max_action_delta=delta if math.isfinite(delta) else None, denoising=kernel.receipts)


def candidates(isolated, inputs, default, default_seed, seeds):
    """K4 includes the default; forked native RNG must preserve later draws."""
    if len(seeds) != 4 or seeds[0] != default_seed or len(set(seeds)) != 4 or any(type(s) is not int or not 0 <= s < 2**63 for s in seeds):
        raise ValueError('v14 four distinct native candidate seeds')
    outputs = [default] + [isolated.infer(inputs, s) for s in seeds[1:]]
    result = []
    for seed, out in zip(seeds, outputs):
        a = out.actions.detach().float().cpu().numpy()[0, :, :12]
        result.append({'seed': seed, 'candidate_ref': action_ref(a), 'action': a.tolist()})
    return result
