"""Portable flow-step adapter for XR1; model integration requires owner validation.

This file does not patch XR1, infer its action semantics, or touch model weights.
"""
from guide_conditioning import flow_velocity


def conditioned_flow_step(x, velocity, time, dt, initial_noise, condition, strength, mode, *, noise_at_one):
    """Adapt model's Euler velocity; time and dt are scalar tensors.

    noise_at_one=True: noise at t=1, clean at 0. False: noise at t=0,
    clean at 1. Caller supplies physical differentiable path and normalized
    mask/values, and must preserve original initial noise for projection.
    """
    if noise_at_one:
        return flow_velocity(x,velocity,time,dt,initial_noise,condition,strength,mode)
    return -flow_velocity(x,-velocity,1-time,-dt,initial_noise,condition,strength,mode)
