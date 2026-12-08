"""Optional geometric consistency, not proof of surface identity."""
import numpy as np
from xr1_wrist_depth import project

def check(stereo_xyz,wrist_pixel,wrist_depth,clip,ee,hand_quat,max_gap_m=.08):
 try:
  if wrist_pixel is None or clip is None or wrist_depth is None:return {"status":"unavailable","reason":"missing_wrist_evidence"}
  stereo=np.asarray(stereo_xyz,float)
  if stereo.shape!=(3,) or not np.isfinite(stereo).all() or not np.isfinite(max_gap_m) or max_gap_m<=0:raise ValueError("invalid_stereo")
  w=project(wrist_pixel,wrist_depth,*clip,ee,hand_quat,camera_offset_from_site_hand=[.05,0.,-.097],camera_quat_hand_xyzw=[.707107,.707107,0.,0.],fovy_deg=75.)
  gap=float(np.linalg.norm(stereo-np.asarray(w["xyz_base"])));return {"status":"agree" if gap<=max_gap_m else "conflict","gap_m":gap,"max_gap_m":max_gap_m,"wrist_xyz_base":w["xyz_base"],"depth_m":w["depth_m"],"scope":"independent sensor hypotheses; not object identity or contact truth"}
 except (ValueError,TypeError,KeyError,IndexError) as exc:return {"status":"unavailable","reason":str(exc)[:160]}
