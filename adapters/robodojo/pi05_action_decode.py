"""Differentiable decoder for this RoboDojo Pi0.5 Aloha configuration."""
import json
from pathlib import Path
import numpy as np
import jax.numpy as jnp

JOINT_MASK=np.array([1,1,1,1,1,1,0,1,1,1,1,1,1,0],dtype=bool)

def load_action_quantiles(path):
    stats=json.loads(Path(path).read_text())['norm_stats']['actions']
    lo=np.asarray(stats['q01'],dtype=np.float32);hi=np.asarray(stats['q99'],dtype=np.float32)
    if lo.shape!=(14,) or hi.shape!=(14,) or not np.isfinite(np.r_[lo,hi]).all() or np.any(hi<lo):raise ValueError('invalid action quantiles')
    return lo,hi

def decode_actions(normalized, state, q01, q99):
    """Model normalized delta actions -> 14 physical joint/clip values.

    Assumes Pi0.5 config pi05_base_aloha_full_sim_arx-x5_seed_0:
    quantile normalization, delta joints and adapt_to_pi=False. state must be
    the physical 14-dimensional Aloha input state from the same observation.
    This is a diagnostic, not a bound or control authorization.
    """
    a=jnp.asarray(normalized);s=jnp.asarray(state);lo=jnp.asarray(q01);hi=jnp.asarray(q99)
    if a.ndim<2 or a.shape[-1]<14 or s.shape[-1]!=14 or lo.shape!=(14,) or hi.shape!=(14,):raise ValueError('invalid action/state shape')
    delta=(a[...,:14]+1.)*0.5*(hi-lo+1e-6)+lo
    return delta+jnp.expand_dims(jnp.where(jnp.asarray(JOINT_MASK),s,0.),axis=-2)
