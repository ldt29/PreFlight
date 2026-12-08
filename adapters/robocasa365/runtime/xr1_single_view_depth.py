"""Depth-supported surface hypothesis in calibrated PandaOmron base frame.

Depth is an additional simulated camera observation, not an object/contact oracle.
"""
import math,numpy as np
from scipy.spatial.transform import Rotation
from core import STEREO

def surface_from_depth(side,pixel_192,depth,near,far,max_spread_m=.04):
 if side not in ("left","right"):raise ValueError("unsupported camera")
 uv=np.asarray(pixel_192,dtype=float);zbuf=np.asarray(depth,dtype=float).squeeze()
 if uv.shape!=(2,) or not np.isfinite(uv).all() or np.any(uv<0) or np.any(uv>=192):raise ValueError("invalid pixel")
 if zbuf.shape!=(256,256):raise ValueError("invalid depth")
 if not np.isfinite(near) or not np.isfinite(far) or not 0<near<far:raise ValueError("invalid clipping calibration")
 xy=uv*(256/192);x,y=np.rint(xy).astype(int)
 if x<2 or y<2 or x>=254 or y>=254:raise ValueError("pixel too near boundary")
 patch=zbuf[y-2:y+3,x-2:x+3]
 if not np.isfinite(patch).all() or np.any(patch<0) or np.any(patch>1):raise ValueError("invalid_depth_patch")
 metric=near/(1-patch*(1-near/far));z=float(np.median(metric));spread=float(np.max(metric)-np.min(metric))
 if not .1<=z<=3. or not np.isfinite(spread) or spread>max_spread_m:raise ValueError("unreliable depth patch")
 f=256/(2*math.tan(math.radians(60)/2));vec=np.array([(xy[0]-128)*z/f,-(xy[1]-128)*z/f,-z]);pos,q=STEREO[side];point=np.asarray(pos)+Rotation.from_quat([q[1],q[2],q[3],q[0]]).apply(vec)
 if not np.isfinite(point).all():raise ValueError("invalid projected point")
 return {"xyz_base":point.tolist(),"depth_m":z,"depth_spread_m":spread,"pixel_256":xy.tolist(),"scope":"surface hypothesis; object identity, contact and reachability unverified"}
