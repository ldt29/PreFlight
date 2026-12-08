"""Differentiable image-plane link6 cost; depth/contact remain unobserved."""
import jax.numpy as jnp
from pi05_spatial_cost import endpoint_path
from pi05_x5_fk import matmul

def project_path(points_world,world_to_camera_cv,intrinsic):
    points=jnp.asarray(points_world);t=jnp.asarray(world_to_camera_cv);k=jnp.asarray(intrinsic)
    if points.ndim!=2 or points.shape[-1]!=3 or t.shape!=(4,4) or k.shape!=(3,3):raise ValueError('invalid projection shape')
    cam=matmul(points,t[:3,:3].T)+t[:3,3];z=cam[:,2];projected=matmul(cam,k.T)
    safe_z=jnp.where(z>1e-4,z,1.)
    return projected[:,:2]/safe_z[:,None],z

def image_endpoint_cost(normalized,state,q01,q99,chain,world_from_base,arm,world_to_camera_cv,intrinsic,target_xy):
    target=jnp.asarray(target_xy)
    if target.shape!=(2,):raise ValueError('invalid target')
    path=endpoint_path(normalized,state,q01,q99,chain,world_from_base,arm)
    pix,z=project_path(path,world_to_camera_cv,intrinsic)
    # Behind-camera candidates must not be interpreted as valid image guidance.
    return jnp.where(jnp.all(z>1e-4),jnp.sum((pix[-1]-target)**2),jnp.asarray(1e9))
