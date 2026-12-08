"""Taskblind fixed metric-depth slabs and 4-connected observed parent subsets."""
import numpy as np
from scipy.ndimage import label
from xr1_general_sensors import array_sha
def surfaces(camera,parents):
 depth=camera['depth_m'];out=[]
 if depth is None:return out
 for parent in parents:
  valid=parent['mask'] & np.isfinite(depth) & (depth>=.05) & (depth<=3)
  bins=np.zeros(depth.shape,dtype=np.int32);bins[valid]=np.floor(depth[valid]/.01).astype(np.int32)
  for slab in sorted(np.unique(bins[valid])):
   labels,n=label(valid & (bins==slab))
   for component in range(1,n+1):
    mask=labels==component;y,x=np.nonzero(mask)
    if len(x)<25:continue
    bbox=[int(x.min()),int(y.min()),int(x.max()),int(y.max())]
    if min(bbox[2]-bbox[0],bbox[3]-bbox[1])<4:continue
    out.append(dict(mask=mask,bbox=bbox,score=parent['score'],mask_sha=array_sha(mask),rgb_sha=parent['rgb_sha'],parent_mask_sha=parent['mask_sha'],parent_mark=parent['mark'],slab=int(slab),depth_span_m=float(np.ptp(depth[mask])),calibration_ref=camera['calibration_ref']))
 for i,p in enumerate(out):p['mark']=i+1
 return out
