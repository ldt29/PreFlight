"""MOKA/ReKep-style public 2D surface keypoint -> calibrated metric hypothesis.

No VLA action, policy input, simulator, object pose or scorer is read/modified.
This geometric lifting helper does NOT establish semantic identity or accuracy.
"""
import hashlib,json
import numpy as np
from xr1_general_sensors import capture

def lift(public_obs,nomination,*,clip_m,observation_ref,max_depth_spread_m=.01):
 if isinstance(max_depth_spread_m,bool) or not isinstance(max_depth_spread_m,(int,float)) or not np.isfinite(max_depth_spread_m) or not 0<max_depth_spread_m<=.04:raise ValueError('keypoint depth threshold cannot exceed existing native cap')
 packet=capture(public_obs,clip_m=clip_m)
 if nomination.get('observation_ref')!=observation_ref or not observation_ref:raise ValueError('keypoint observation mismatch')
 if nomination.get('phase')!='approach':raise ValueError('point profile supports approach only')
 if nomination.get('point_role') not in ('approach','grasp_contact','functional_contact'):raise ValueError('keypoint role required')
 for name in ['object','part','observable_evidence']:
  if not isinstance(nomination.get(name),str) or not nomination[name].strip():raise ValueError('keypoint semantic evidence missing')
 confidence=nomination.get('confidence')
 if isinstance(confidence,bool) or not isinstance(confidence,(int,float)) or not np.isfinite(confidence) or not 0<=confidence<=1:raise ValueError('keypoint raw confidence')
 cameras={c['name']:c for c in packet.cameras};camera=cameras.get(nomination.get('camera'))
 if camera is None or camera['depth_m'] is None:raise ValueError('keypoint camera depth unavailable')
 uv=np.asarray(nomination.get('pixel_xy'),dtype=float)
 if uv.shape!=(2,) or not np.isfinite(uv).all() or np.any(uv<2) or np.any(uv>=254):raise ValueError('keypoint pixel outside native full image')
 if nomination.get('image_size')!=[256,256]:raise ValueError('keypoint pixel encoding mismatch')
 x,y=np.rint(uv).astype(int);patch=camera['depth_m'][y-2:y+3,x-2:x+3]
 if patch.shape!=(5,5) or not np.isfinite(patch).all() or np.any(patch<.05) or np.any(patch>3):raise ValueError('keypoint depth invalid')
 spread=float(patch.max()-patch.min())
 if spread>max_depth_spread_m:raise ValueError('keypoint local depth discontinuity')
 # Use the selected pixel, not a box centroid or a guessed free-space height.
 depth=float(camera['depth_m'][y,x]);optical=np.linalg.solve(camera['intrinsics'],np.array([uv[0],uv[1],1.]))*depth
 world=camera['world_from_camera']@np.r_[optical,1.];base=np.linalg.solve(packet.world_from_base,world)[:3]
 source={'observation_ref':observation_ref,'camera':camera['name'],'pixel_xy':uv.tolist(),'image_size':[256,256],'depth_source':camera['depth_source'],'depth_m':depth,'depth_spread_m':spread,'max_depth_spread_m':max_depth_spread_m,'calibration_ref':camera['calibration_ref'],'robot_ref':packet.robot_ref,'source_hashes':packet.source_hashes,'object':nomination['object'],'part':nomination['part'],'point_role':nomination['point_role'],'observable_evidence':nomination['observable_evidence'],'confidence_kind':'uncalibrated model score, not target error probability'}
 ref=hashlib.sha256(json.dumps(source,sort_keys=True,separators=(',',':')).encode()).hexdigest()
 return {'target_mode':'absolute','target_base_m':base.tolist(),'target_world_m':world[:3].tolist(),'frame':'base','phase':'approach','target_ref':ref,'target_source':'current_public_rgbd_surface_keypoint','confidence':float(confidence),'evidence':source,'scope':'Single visible-surface geometric hypothesis, NOT verified identity/grasp/contact/clearance or <=1cm error certificate; independent native guards required.'}
