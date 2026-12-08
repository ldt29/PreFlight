"""Fresh visual evidence for waypoint review, never a geometry oracle."""
import math

def from_evidence(decision,evidence,step):
 if type(step) is not int or step<0 or not isinstance(evidence,dict) or not isinstance(decision,dict):return None
 source=evidence.get("source")
 if source=="model_stereo": items=[("left",evidence.get("left")),("right",evidence.get("right"))]
 elif source in ("model_single_view_depth","model_wrist_depth") and evidence.get("camera") in ("left","right","wrist"):items=[(evidence["camera"],evidence.get("pixel"))]
 else:return None
 pixels={}
 for side,p in items:
  if not isinstance(p,(list,tuple)) or len(p)!=2:return None
  try:v=[float(x) for x in p]
  except (TypeError,ValueError,OverflowError):return None
  if not all(math.isfinite(x) and 0<=x<192 for x in v):return None
  pixels[side]=[x*256/192 for x in v]
 return {"step":step,"pixels_256":pixels,"label":str(decision.get("label", ""))[:100],"part":str(decision.get("part", ""))[:100],"phase":str(decision.get("phase", ""))[:30],"source":source}

def current(hint,step):
 if not isinstance(hint,dict) or type(step) is not int or hint.get("step")!=step:return None
 return hint


def marked_images(images, anchor):
 """Return labeled copies showing same-observation pixel hypotheses, never identity proof."""
 import numpy as np
 from PIL import Image, ImageDraw
 if not isinstance(anchor,dict) or not isinstance(anchor.get("pixels_256"),dict):return []
 from core import CAMERAS
 out=[]
 for side,point in sorted(anchor["pixels_256"].items()):
  key=CAMERAS.get(side,side)
  if key not in images and side in images:key=side
  if key not in images:continue
  frame=np.asarray(images[key]);xy=np.asarray(point,float)
  if frame.shape!=(256,256,3) or frame.dtype!=np.uint8 or xy.shape!=(2,) or not np.isfinite(xy).all() or np.any(xy<0) or np.any(xy>=256):continue
  im=Image.fromarray(frame.copy());draw=ImageDraw.Draw(im);x,y=map(float,xy)
  draw.ellipse((x-7,y-7,x+7,y+7),outline=(255,0,255),width=2)
  out.append(("anchor_"+side,np.asarray(im)))
  # Magnify the same pixels, without claiming new or independent evidence.
  x0=max(0,min(160,int(round(x))-48));y0=max(0,min(160,int(round(y))-48))
  crop=Image.fromarray(frame.copy()).crop((x0,y0,x0+96,y0+96)).resize((384,384),Image.Resampling.NEAREST)
  draw_crop=ImageDraw.Draw(crop);cx=(x-x0)*4;cy=(y-y0)*4
  draw_crop.ellipse((cx-20,cy-20,cx+20,cy+20),outline=(255,0,255),width=3)
  out.append(("anchor_crop_"+side,np.asarray(crop)))
 return out
