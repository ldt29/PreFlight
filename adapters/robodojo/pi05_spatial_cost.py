"""Offline differentiable Pi0.5 EE path cost; not an execution controller."""
import jax
import jax.numpy as jnp
from pi05_action_decode import decode_actions
from pi05_x5_fk import link6_in_base,matmul

def endpoint_path(normalized, state, q01, q99, chain, world_from_base, arm):
    if arm not in ('left','right'):raise ValueError('invalid arm')
    a=jnp.asarray(normalized);base=jnp.asarray(world_from_base)
    if a.ndim!=2 or base.shape!=(4,4):raise ValueError('expected unbatched sequence and 4x4 base')
    absolute=decode_actions(a,state,q01,q99);start=0 if arm=='left' else 7
    def position(row):
        t=matmul(base,link6_in_base(row[start:start+6],chain))
        return t[:3,3]
    return jax.vmap(position)(absolute)

def endpoint_cost(normalized, state, q01, q99, chain, world_from_base, arm, target_world):
    target=jnp.asarray(target_world)
    if target.shape!=(3,):raise ValueError('invalid target')
    path=endpoint_path(normalized,state,q01,q99,chain,world_from_base,arm)
    return jnp.sum((path[-1]-target)**2)
