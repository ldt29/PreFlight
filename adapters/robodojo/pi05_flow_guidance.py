"""Offline flow-step guidance primitive; not an online action controller."""
import jax
import jax.numpy as jnp

def guided_step(x_t, v_t, time, dt, strength, cost, max_grad_norm):
    """Bounded gradient of terminal estimate; frozen velocity approximation.

    time descends from 1 to 0 and dt is negative. cost consumes a predicted
    normalized final action sequence. Bounds only the normalized gradient;
    caller must separately validate physical limits, geometry, and observations.
    """
    base=x_t+dt*v_t
    def steer(_):
        fixed_v=jax.lax.stop_gradient(v_t)
        gradient=jax.grad(lambda z:cost(z-time*fixed_v))(x_t)
        norm=jnp.linalg.norm(gradient)
        scale=jnp.minimum(1.,jnp.asarray(max_grad_norm)/(norm+1e-12))
        corrected=base-jnp.abs(dt)*strength*gradient*scale
        valid=jnp.all(jnp.isfinite(gradient)) & jnp.isfinite(strength) & (strength>0) & (max_grad_norm>0)
        return jnp.where(valid,corrected,base)
    return jax.lax.cond(jnp.asarray(strength)==0,lambda _:base,steer,operand=None)
