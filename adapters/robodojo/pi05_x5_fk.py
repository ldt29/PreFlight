"""Differentiable X5 link6 FK from the shipped URDF; not control-validated."""
import xml.etree.ElementTree as ET
import numpy as np
import jax
import jax.numpy as jnp

def _values(element, key, default):
    return np.asarray([float(x) for x in element.get(key,default).split()],dtype=np.float64)

def load_chain(path):
    root=ET.parse(path).getroot();chain=[];parent='base_link'
    for i in range(1,7):
        joint=root.find("joint[@name='joint%d']" % i)
        if joint is None or joint.get('type')!='revolute':raise ValueError('unexpected joint')
        if joint.find('parent').get('link')!=parent:raise ValueError('unexpected kinematic chain')
        origin=joint.find('origin');axis=joint.find('axis')
        xyz=_values(origin,'xyz','0 0 0');rpy=_values(origin,'rpy','0 0 0');v=_values(axis,'xyz','1 0 0')
        if xyz.shape!=(3,) or rpy.shape!=(3,) or v.shape!=(3,) or not np.isfinite(np.r_[xyz,rpy,v]).all() or np.linalg.norm(v)<1e-9:raise ValueError('invalid URDF')
        v=v/np.linalg.norm(v); parent=joint.find('child').get('link');chain.append((xyz,rpy,v))
    if parent!='link6':raise ValueError('unexpected end link')
    return tuple(chain)

def _rot(axis, angle):
    x,y,z=axis;c=jnp.cos(angle);s=jnp.sin(angle);d=1-c
    return jnp.array([[c+x*x*d,x*y*d-z*s,x*z*d+y*s], [y*x*d+z*s,c+y*y*d,y*z*d-x*s], [z*x*d-y*s,z*y*d+x*s,c+z*z*d]])

def matmul(a,b):
    """Local full-precision geometry; never changes frozen-policy global precision."""
    return jnp.matmul(a,b,precision=jax.lax.Precision.HIGHEST)

def link6_in_base(q,chain):
    """Return 4x4 base_from_link6; q is six joint radians, gripper excluded."""
    q=jnp.asarray(q)
    if q.shape!=(6,) or len(chain)!=6:raise ValueError('expected six joints')
    t=jnp.eye(4,dtype=q.dtype)
    for i,(xyz,rpy,axis) in enumerate(chain):
        r,p,y=jnp.asarray(rpy,dtype=q.dtype); a=jnp.asarray(axis,dtype=q.dtype)
        orientation=matmul(matmul(_rot(jnp.array([0.,0.,1.]),y),_rot(jnp.array([0.,1.,0.]),p)),_rot(jnp.array([1.,0.,0.]),r))
        origin=jnp.eye(4,dtype=q.dtype).at[:3,:3].set(orientation).at[:3,3].set(jnp.asarray(xyz,dtype=q.dtype))
        motion=jnp.eye(4,dtype=q.dtype).at[:3,:3].set(_rot(a,q[i]));t=matmul(matmul(t,origin),motion)
    return t
