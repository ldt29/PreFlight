"""Project wrist RGB-D surface using explicit robot sensor calibration.

Caller must independently establish camera mount and depth conventions. This
module does not establish object identity, reachability or contact.
"""
import math
import numpy as np
from scipy.spatial.transform import Rotation

def project(pixel_192,depth,near,far,ee_site_base,hand_quat_xyzw,*,camera_offset_from_site_hand,camera_quat_hand_xyzw,fovy_deg,max_spread_m=.04):
 uv=np.asarray(pixel_192,dtype=float);zbuf=np.asarray(depth,dtype=float).squeeze();ee=np.asarray(ee_site_base,dtype=float);offset=np.asarray(camera_offset_from_site_hand,dtype=float);qh=np.asarray(hand_quat_xyzw,dtype=float);qc=np.asarray(camera_quat_hand_xyzw,dtype=float)
 if uv.shape!=(2,) or np.any(~np.isfinite(uv)) or np.any(uv<0) or np.any(uv>=192):raise ValueError("invalid_pixel")
 if zbuf.shape!=(256,256):raise ValueError("invalid_depth")
 if ee.shape!=(3,) or offset.shape!=(3,) or qh.shape!=(4,) or qc.shape!=(4,) or any(not np.isfinite(x).all() for x in (ee,offset,qh,qc)) or abs(np.linalg.norm(qh)-1)>.01 or abs(np.linalg.norm(qc)-1)>.01:raise ValueError("invalid_pose")
 if not all(np.isfinite(x) for x in (near,far,fovy_deg,max_spread_m)) or not 0<near<far or not 1<fovy_deg<179 or max_spread_m<=0:raise ValueError("invalid_calibration")
 xy=uv*(256/192);x,y=np.rint(xy).astype(int)
 if x<2 or y<2 or x>=254 or y>=254:raise ValueError("pixel_near_boundary")
 patch=zbuf[y-2:y+3,x-2:x+3]
 if not np.isfinite(patch).all() or np.any(patch<0) or np.any(patch>1):raise ValueError("invalid_depth_patch")
 metric=near/(1-patch*(1-near/far));z=float(np.median(metric));spread=float(np.max(metric)-np.min(metric))
 if not .05<=z<=3. or not np.isfinite(spread) or spread>max_spread_m:raise ValueError("unreliable_depth_patch")
 f=256/(2*math.tan(math.radians(fovy_deg)/2));camera_point=np.array([(xy[0]-128)*z/f,-(xy[1]-128)*z/f,-z]);hand=Rotation.from_quat(qh);point=ee+hand.apply(offset+Rotation.from_quat(qc).apply(camera_point))
 return {"xyz_base":point.tolist(),"depth_m":z,"depth_spread_m":spread,"pixel_256":xy.tolist(),"scope":"wrist RGB-D surface hypothesis; not object identity, reachability or grasp"}
