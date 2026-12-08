"""Conservative camera-z depth backprojection for simulator sensor probes."""
import numpy as np

def depth_target(depth, uv, intrinsic, world_to_cv, radius=1, max_spread_m=.03):
    a=np.asarray(depth,dtype=float);k=np.asarray(intrinsic,dtype=float);t=np.asarray(world_to_cv,dtype=float);p=np.asarray(uv,dtype=float)
    if a.ndim!=2 or k.shape!=(3,3) or t.shape!=(4,4) or p.shape!=(2,) or not np.isfinite(k).all() or not np.isfinite(t).all() or not np.isfinite(p).all():raise ValueError("invalid inputs")
    if type(radius) is not int or not 0<=radius<=5 or not np.isfinite(max_spread_m) or max_spread_m<=0:raise ValueError("invalid quality bounds")
    x,y=np.rint(p).astype(int)
    if x<radius or y<radius or x>=a.shape[1]-radius or y>=a.shape[0]-radius:raise ValueError("target patch outside image")
    values=a[y-radius:y+radius+1,x-radius:x+radius+1].reshape(-1)
    if not np.isfinite(values).all() or np.any(values<=0):raise ValueError("invalid depth")
    spread=float(values.max()-values.min())
    if spread>max_spread_m:raise ValueError("depth discontinuity")
    z=float(np.median(values));ray=np.linalg.solve(k,np.array([p[0],p[1],1.]));ray=ray/ray[2];world=np.linalg.solve(t,np.r_[ray*z,1.])
    if not np.isfinite(world).all() or abs(world[3])<1e-9:raise ValueError("invalid transform")
    return {"world_xyz":(world[:3]/world[3]).tolist(),"depth_m":z,"spread_m":spread,"scope":"sensor geometry only; target identity, contact and collision unverified"}
