"""Differentiable nominal PandaOmron OSC command path, pending DEV calibration.

This predicts a base-relative target path, not measured robot motion. The OSC
controller consumes clipped base-frame deltas; dynamics, contacts, base/torso
motion and action latency must be measured before this can guide a rollout.
"""
import torch

def decode_ee_path(normalized, ee_start, mean, std, response_gain=1.0):
    if normalized.shape[-1] < 12:raise ValueError('XR1 action requires 12 dimensions')
    if not 0 <= float(response_gain) <= 1:raise ValueError('invalid response gain')
    mean=torch.as_tensor(mean,device=normalized.device,dtype=normalized.dtype)
    std=torch.as_tensor(std,device=normalized.device,dtype=normalized.dtype)
    xyz=torch.as_tensor(ee_start,device=normalized.device,dtype=normalized.dtype)
    physical=normalized*std+mean
    delta=physical[..., :3].clamp(-1,1)*(.05*float(response_gain))
    return xyz.unsqueeze(-2)+delta.cumsum(dim=-2)
