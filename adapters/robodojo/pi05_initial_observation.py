"""Persist first policy-visible RGB for offline comparability audit."""
import hashlib,json
from pathlib import Path
import numpy as np
from PIL import Image

def save_first_rgb(vision,out):
 out=Path(out);record={}
 for name in ("cam_head","cam_left_wrist","cam_right_wrist"):
  obj=vision.get(name)
  if not isinstance(obj,dict):continue
  frame=obj.get("color",obj.get("rgb"))
  if frame is None:continue
  x=np.asarray(frame,dtype=np.uint8)
  if x.ndim!=3 or x.shape[-1]!=3:raise ValueError("invalid policy RGB: "+name)
  path=out/("initial_"+name+".png")
  with path.open("xb") as f:Image.fromarray(x).save(f,format="PNG")
  record[name]={"shape":list(x.shape),"raw_sha256":hashlib.sha256(x.tobytes()).hexdigest(),"png_sha256":hashlib.sha256(path.read_bytes()).hexdigest()}
 if "cam_head" not in record:raise ValueError("policy head RGB missing")
 with (out/"initial_rgb_manifest.json").open("x") as f:json.dump({"scope":"first policy-visible RGB only, no private simulator state","views":record},f,indent=2)
 return record

def save_first_policy_fingerprint(vision,state,calibration,instruction,out):
 """Hash policy-visible initial inputs only; never persist their raw values."""
 channels={}
 for camera in ('cam_head','cam_left_wrist','cam_right_wrist'):
  obj=vision.get(camera)
  if not isinstance(obj,dict):continue
  for name in ('color','depth'):
   if obj.get(name) is None:continue
   array=np.ascontiguousarray(obj[name])
   if array.dtype.hasobject:raise ValueError('invalid observation dtype')
   channels[camera+'.'+name]={'shape':list(array.shape),'dtype':array.dtype.str,'sha256':hashlib.sha256(array.tobytes()).hexdigest()}
 array=np.ascontiguousarray(state)
 if array.dtype.hasobject:raise ValueError('invalid state dtype')
 state_record={'shape':list(array.shape),'dtype':array.dtype.str,'sha256':hashlib.sha256(array.tobytes()).hexdigest()}
 cal_bytes=json.dumps(calibration,sort_keys=True,separators=(',',':'),allow_nan=False).encode() if calibration is not None else None
 instruction_bytes=instruction.encode() if isinstance(instruction,str) else None
 record={'scope':'first policy-visible image/depth, state, public calibration and task text hashes only','channels':channels,'state':state_record,'calibration_sha256':hashlib.sha256(cal_bytes).hexdigest() if cal_bytes is not None else None,'instruction_sha256':hashlib.sha256(instruction_bytes).hexdigest() if instruction_bytes is not None else None}
 with (Path(out)/'initial_policy_fingerprint.json').open('x') as f:json.dump(record,f,indent=2,allow_nan=False)
 return record
