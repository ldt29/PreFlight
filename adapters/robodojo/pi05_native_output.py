"""Decode sampled actions with the installed frozen policy's output transform.

Use the same transformed state that was supplied to sampling, including its
normalization/float32 conversion. Preserve native output dtype and copy inputs
because installed transforms may mutate arrays in place. No sampling or RNG.
"""
import numpy as np


def decode_policy_actions(policy, sampled, transformed_state):
    actions = np.asarray(sampled)
    state = np.asarray(transformed_state)
    if actions.ndim != 3 or actions.shape[0] != 1 or state.ndim != 2 or state.shape[0] != 1:
        raise ValueError('one bound policy batch required')
    if not np.isfinite(actions).all() or not np.isfinite(state).all():
        raise ValueError('nonfinite bound policy output/state')
    result = policy._output_transform({'actions': actions[0].copy(), 'state': state[0].copy()})
    physical = np.asarray(result['actions'])
    if physical.shape != (actions.shape[1], 14) or not np.isfinite(physical).all():
        raise ValueError('invalid native physical output')
    return physical.copy()
