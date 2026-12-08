"""Bounded prior policy-visible head observations; never infer physical truth."""
import hashlib,io
import numpy as np
from PIL import Image,ImageDraw
class VisualHistory:
 def __init__(self,limit=4):
  if type(limit) is not int or not 1<=limit<=8:raise ValueError("invalid limit")
  self.limit=limit;self.rows=[]
 def record(self,chunk,rgb):
  a=np.asarray(rgb)
  if type(chunk) is not int or chunk<0 or a.dtype!=np.uint8 or a.ndim!=3 or a.shape[2]!=3:raise ValueError("invalid observation")
  self.rows.append((chunk,hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest(),a.copy()))
  self.rows=self.rows[-self.limit:]
 def append(self,png):
  if not self.rows:return png,[]
  base=Image.open(io.BytesIO(png)).convert("RGB")
  out=Image.new("RGB",(max(base.width,320*len(self.rows)),base.height+264),"black");out.paste(base,(0,0));draw=ImageDraw.Draw(out);meta=[]
  for i,(chunk,sha,a) in enumerate(self.rows):
   draw.text((i*320+4,base.height+4),"past observation chunk %d"%chunk,fill="white")
   im=Image.fromarray(a);im.thumbnail((320,240),Image.Resampling.LANCZOS);out.paste(im,(i*320,base.height+24));meta.append({"chunk":chunk,"raw_rgb_sha256":sha})
  f=io.BytesIO();out.save(f,format="PNG")
  return f.getvalue(),meta
