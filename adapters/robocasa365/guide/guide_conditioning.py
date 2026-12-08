"""Experimental, serial, training-free flow conditioning. No policy weights changed."""
from dataclasses import dataclass
from copy import deepcopy
from threading import Lock
import torch
import torch.nn.functional as F

def effective_strength(strength, confidence, c0):
    """GUIDE v2 confidence rule; no guidance for missing/low confidence."""
    if not 0 <= float(c0) < 1 or not 0 <= float(confidence) <= 1:
        raise ValueError('invalid confidence or threshold')
    return float(strength) * max(0., min(1., (float(confidence)-float(c0))/(1.-float(c0))))

@dataclass
class Condition:
    target: object = None
    obstacles: object = ()  # [(xyz, radius)] in same frame as path
    path: object = None    # differentiable normalized chunk -> [..., horizon, xyz]
    mask: object = None    # normalized chunk mask, broadcastable
    values: object = None  # clean normalized values, broadcastable
    goal_weight: float = 1.0
    collision_weight: float = 0.0
    smooth_weight: float = 0.0
    margin: float = 0.03
    temperature: float = 0.02


def cost(clean, c):
    value = clean.new_zeros(())
    if c.target is not None or (c.collision_weight and len(c.obstacles)):
        if c.path is None:
            raise ValueError('a differentiable physical EE path decoder is required')
        path = c.path(clean)
        if c.target is not None:
            target = torch.as_tensor(c.target, device=clean.device, dtype=clean.dtype)
            value = value + c.goal_weight * (path[..., -1, :] - target).square().sum()
        for center, radius in c.obstacles:
            center = torch.as_tensor(center, device=clean.device, dtype=clean.dtype)
            distance = torch.linalg.vector_norm(path - center, dim=-1) - radius
            value = value + c.collision_weight * (c.temperature * F.softplus((c.margin-distance)/c.temperature)).sum()
    if c.smooth_weight:
        value = value + c.smooth_weight * (clean[..., 2:, :] - 2*clean[..., 1:-1, :] + clean[..., :-2, :]).square().sum()
    return value


def flow_velocity(x, velocity, time, dt, initial_noise, condition, strength, mode):
    """Return velocity with stopped-model-gradient clean estimate, and projection.

    `time` is noise fraction: 1 at noise, 0 at clean. dt is negative. G2
    uses the same initial noise at each time; final masked values are exact.
    """
    if strength == 0 or condition is None:
        return velocity
    v = velocity
    if 'G1' in mode:
        with torch.inference_mode(False), torch.enable_grad():
            clean = (x - time * velocity).detach().clone().requires_grad_(True)
            objective = cost(clean, condition)
            if objective.requires_grad:
                grad, = torch.autograd.grad(objective, clean)
                v = v + strength * grad.detach()
    if 'G2' in mode:
        if condition.mask is None or condition.values is None:
            raise ValueError('G2 requires mask and normalized clean values')
        mask = torch.as_tensor(condition.mask, device=x.device, dtype=torch.bool)
        values = torch.as_tensor(condition.values, device=x.device, dtype=x.dtype)
        next_time = (time + dt).clamp(min=0)
        projected = (1-next_time)*values + next_time*initial_noise
        alpha=torch.as_tensor(strength,device=x.device,dtype=x.dtype).clamp(0,1)
        blended=(1-alpha)*(x+v*dt)+alpha*projected
        v = torch.where(mask, (blended-x)/dt, v)
    return v

class GuidedLingBot:
    """Owns a dedicated server. Do not invoke its policy concurrently."""
    def __init__(self, policy):
        self.policy = policy
        self.lock = Lock()

    def infer(self, observation, seed, cond=None, mode='G1', strength=0.0, steps=None):
        if mode not in ('G1', 'G2', 'G1+G2'):
            raise ValueError('unknown mode')
        model = self.policy.vla.model
        with self.lock:
            original_sample, original_velocity = model.sample_actions, model.predict_velocity
            calls = 0
            noise = None
            dt = None
            def sample(images, img_masks, lang_tokens, lang_masks, state, *args, **kwargs):
                nonlocal calls, noise, dt
                calls += 1
                if calls != 1 or kwargs.get('noise') is not None:
                    raise RuntimeError('unexpected sampler invocation')
                gen = torch.Generator(device=state.device).manual_seed(int(seed))
                shape = (state.shape[0], model.config.n_action_steps, model.config.max_action_dim)
                noise = torch.randn(shape, device=state.device, dtype=state.dtype, generator=gen)
                kwargs['noise'] = noise.clone()
                if steps is not None:
                    if int(steps) <= 0: raise ValueError('steps must be positive')
                    kwargs['num_steps'] = int(steps)
                n_steps = kwargs.get('num_steps') or model.config.num_steps
                dt = torch.tensor(-1.0/n_steps, dtype=state.dtype, device=state.device)
                return original_sample(images, img_masks, lang_tokens, lang_masks, state, *args, **kwargs)
            def velocity(state, prefix_pad_masks, past_key_values, x, t):
                v = original_velocity(state, prefix_pad_masks, past_key_values, x, t)
                # The deployed server samples one observation at a time.
                if t.numel() != 1:
                    raise ValueError('only a single observation is supported')
                weight = strength(t.reshape(())) if callable(strength) else strength
                return flow_velocity(x, v, t.reshape(()), dt, noise, cond, weight, mode)
            model.sample_actions = sample
            if cond is not None and strength != 0:
                model.predict_velocity = velocity
            try:
                result = self.policy.infer(deepcopy(observation))
                if calls != 1:
                    raise RuntimeError('sampler was not invoked exactly once')
                return result
            finally:
                model.sample_actions, model.predict_velocity = original_sample, original_velocity


def guided_sample(policy, obs, cond=None, mode='G1', strength=0.0, seed=0, steps=None):
    return policy.infer(obs, seed, cond=cond, mode=mode, strength=strength, steps=steps)
