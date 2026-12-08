"""X5 jaw-joint midpoint proxy, not a fingertip or collision model."""
import xml.etree.ElementTree as ET
import numpy as np
import jax
import jax.numpy as jnp
from pi05_action_decode import decode_actions
from pi05_x5_fk import link6_in_base,matmul

def load_jaw_center(urdf):
    root=ET.parse(urdf).getroot();xyz=[]
    for name in ("joint7","joint8"):
        joint=root.find("joint[@name="+chr(39)+name+chr(39)+"]")
        if joint is None or joint.find("parent").get("link")!="link6":raise ValueError("unexpected jaw joint")
        v=np.fromstring(joint.find("origin").get("xyz"),sep=" ")
        if v.shape!=(3,) or not np.isfinite(v).all():raise ValueError("invalid jaw origin")
        xyz.append(v)
    return (xyz[0]+xyz[1])/2

def jaw_path(normalized,state,q01,q99,chain,world_from_base,arm,offset):
    if arm not in ("left","right"):raise ValueError("invalid arm")
    a=decode_actions(normalized,state,q01,q99);base=jnp.asarray(world_from_base);off=jnp.r_[jnp.asarray(offset),jnp.ones((1,))];start=0 if arm=="left" else 7
    return jax.vmap(lambda row:matmul(matmul(base,link6_in_base(row[start:start+6],chain)),off)[:3])(a)

def jaw_endpoint_cost(normalized,state,q01,q99,chain,world_from_base,arm,offset,target):
    delta=jaw_path(normalized,state,q01,q99,chain,world_from_base,arm,offset)[-1]-jnp.asarray(target)
    return jnp.sum(delta**2)
