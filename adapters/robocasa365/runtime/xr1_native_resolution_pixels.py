"""Map 256x256 model image pixels to the existing 192-grid geometry API."""
import math

def map_decision(decision):
 result=dict(decision)
 for key in ("left_pixel","right_pixel","wrist_pixel"):
  pixel=result.get(key)
  if pixel is None:continue
  if not isinstance(pixel,(list,tuple)) or len(pixel)!=2:raise ValueError("invalid_native_pixel")
  try: x,y=map(float,pixel)
  except (TypeError,ValueError):raise ValueError("invalid_native_pixel")
  if not all(math.isfinite(v) and 0<=v<256 for v in (x,y)):raise ValueError("invalid_native_pixel")
  result[key]=[x*.75,y*.75]
 return result

def prior_pixels_for_model(decision):
 out={}
 for key in ("left_pixel","right_pixel","wrist_pixel"):
  v=decision.get(key);out[key]=None if v is None else [float(x)*256/192 for x in v]
 return out
