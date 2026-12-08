"""Rank-derived selected-arm physical TCP cost; no command-space quaternion mean."""
import jax
import jax.numpy as jnp
from pi05_action_decode import decode_actions
from pi05_x5_fk import matmul


def make_path_cost(*,arm,horizon,state,q01,q99,base,tcp_offset,reference_world_m,fk,chain):
 if arm not in ('left','right') or horizon<1:raise ValueError('selected arm/executed prefix required')
 start=0 if arm=='left' else 7
 state,lo,hi,root,offset,reference=map(jnp.asarray,(state,q01,q99,base,tcp_offset,reference_world_m))
 if reference.shape!=(horizon,3) or root.shape!=(4,4) or offset.shape!=(3,):raise ValueError('physical path reference/frame required')
 root=jax.lax.stop_gradient(root);reference=jax.lax.stop_gradient(reference);offset=jnp.r_[offset,jnp.ones(1)]
 def cost(actions):
  physical=decode_actions(actions[0,:horizon],state,lo,hi)
  path=jax.vmap(lambda q:matmul(matmul(root,fk(q,chain)),offset)[:3])(physical[:,start:start+6])
  return jnp.mean(jnp.sum(jnp.square(path-reference),axis=-1))
 return cost
