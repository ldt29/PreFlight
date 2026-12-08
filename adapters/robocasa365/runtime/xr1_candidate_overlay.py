"""Policy-visible candidate path overlay; nominal proxy, not predicted success."""
import math
import numpy as np
from PIL import Image,ImageDraw
from scipy.spatial.transform import Rotation
from core import STEREO

def project_base(point,side):
 if side not in STEREO:raise ValueError('invalid camera')
 point=np.asarray(point,float)
 if point.shape!=(3,) or not np.isfinite(point).all():raise ValueError('invalid point')
 pos,q=STEREO[side];v=Rotation.from_quat([q[1],q[2],q[3],q[0]]).inv().apply(point-np.asarray(pos));z=-float(v[2])
 if z<=.02:return None
 f=256/(2*math.tan(math.radians(60)/2));uv=[128+f*v[0]/z,128-f*v[1]/z]
 if not np.isfinite(uv).all() or any(x<0 or x>=256 for x in uv):return None
 return [float(x) for x in uv]

def overlay(rgb,candidate,ee,side,*,indices=(3,7,11,15),waypoint=None):
 frame=np.asarray(rgb,dtype=np.uint8);a=np.asarray(candidate,float);start=np.asarray(ee,float)
 if frame.shape!=(256,256,3) or a.shape!=(16,12) or not np.isfinite(a).all() or start.shape!=(3,) or not np.isfinite(start).all():raise ValueError('invalid preview input')
 path=start+np.cumsum(np.clip(a[:,:3],-1,1)*(.05*.22019056029085984),axis=0);points=[];image=Image.fromarray(frame.copy());draw=ImageDraw.Draw(image)
 if not indices or any(type(i) is not int or i<0 or i>=16 for i in indices):raise ValueError("invalid preview indices")
 for i in indices:
  uv=project_base(path[i],side)
  if uv is not None:
   x,y=uv;draw.ellipse((x-2,y-2,x+2,y+2),fill=(255,30,30),outline=(255,255,255),width=1);points.append({'candidate_step':i+1,'pixel_256':uv})
 if waypoint is not None:
  uv=project_base(waypoint,side)
  if uv is not None:
   x,y=uv;draw.line((x-4,y,x+4,y),fill=(0,255,255),width=2);draw.line((x,y-4,x,y+4),fill=(0,255,255),width=2)
 return np.asarray(image),points
