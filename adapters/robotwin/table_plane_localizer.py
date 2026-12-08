"""Calibrated image-ray intersection with a caller-provided horizontal plane.

Returns an observed image point on that plane, not an object center estimate.
The caller must establish the pixel, height, and whether this surface model holds.
"""
import numpy as np

def point_on_world_plane(pixel_xy, intrinsic_K, extrinsic_cv, height_m):
    uv=np.asarray(pixel_xy,dtype=float);K=np.asarray(intrinsic_K,dtype=float);E=np.asarray(extrinsic_cv,dtype=float)
    if uv.shape!=(2,) or K.shape!=(3,3) or E.shape!=(3,4) or not all(np.isfinite(x).all() for x in (uv,K,E)) or not np.isfinite(height_m):raise ValueError('invalid camera, pixel or plane')
    R=E[:,:3]
    if np.linalg.norm(R.T@R-np.eye(3))>1e-3 or abs(np.linalg.det(R)-1)>1e-3:raise ValueError('extrinsic rotation must be rigid')
    origin=-R.T@E[:,3]
    try: ray=R.T@np.linalg.solve(K,np.r_[uv,1.])
    except np.linalg.LinAlgError as e:raise ValueError('invalid intrinsic matrix') from e
    if abs(ray[2])<1e-8:raise ValueError('ray parallel to plane')
    distance=(height_m-origin[2])/ray[2]
    if distance<=0:raise ValueError('plane behind camera')
    return origin+distance*ray
