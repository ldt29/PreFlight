"""Dojo adaptation of OmniGuide clean proposal and VLS progress attenuation.

Source ideas: OmniGuide OpenPI663f1cb2 pi0_pytorch.py1489,1581 Apache-2.0;
VLS b6e87edc core/pi05_steer.py240–275 MIT. Reimplemented JAX arithmetic:
positive squared cost (minimize), stopped velocity, time1→0, late<=.8,
per-action gradient clip1, normalized correction clip.02. No foreign decoder.
"""
import jax
import jax.numpy as jnp


def step(x,v,time,dt,strength,cost,baseline,*,start=.8,gradient_cap=1.,step_cap=.02):
    clean=x-time*jax.lax.stop_gradient(v)
    value,gradient=jax.value_and_grad(cost)(clean)
    active=(time<=start+1e-6)&(strength>0)
    initial=jnp.where((baseline<0)&active,value,baseline)
    progress=jnp.clip(1-value/jnp.maximum(initial,1e-12),0.,1.)
    attenuation=2/(1+jnp.exp(6*progress))
    effective=jnp.where(active&(initial>1e-12)&jnp.isfinite(value),strength*attenuation,0.)
    norm=jnp.linalg.norm(gradient,axis=-1,keepdims=True)
    clipped=gradient*jnp.minimum(1.,gradient_cap/(norm+1e-12))
    correction=-jnp.abs(dt)*effective*clipped
    length=jnp.linalg.norm(correction,axis=-1,keepdims=True)
    correction*=jnp.minimum(1.,step_cap/(length+1e-12))
    valid=jnp.isfinite(value)&jnp.all(jnp.isfinite(gradient))&jnp.isfinite(strength)
    correction=jnp.where(valid,correction,jnp.zeros_like(correction))
    out=x+dt*v+correction
    trace=jnp.stack([time,value,effective,jnp.max(norm),jnp.max(jnp.linalg.norm(correction,axis=-1)),
        jnp.any(norm>gradient_cap).astype(x.dtype),jnp.any(length>step_cap).astype(x.dtype),valid.astype(x.dtype)])
    return out,initial,trace
