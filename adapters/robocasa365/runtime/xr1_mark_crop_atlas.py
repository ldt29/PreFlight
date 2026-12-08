"""Current-view RGB/mask crop atlases for numbered-mark identity selection.

No new geometry or labels are generated. Each inset is a magnified view of the
same image and numbered mask; other admission checks are unchanged.
"""
import numpy as np
from PIL import Image,ImageDraw
from xr1_general_sensors import array_sha

def crop_atlases(sensor, by_camera):
 result=[]
 for camera in sensor.cameras:
  name=camera['name'];rgb=np.asarray(camera['rgb']);proposals=by_camera[name]
  if rgb.shape!=(256,256,3) or rgb.dtype!=np.uint8:raise ValueError('native RGB required')
  for start in range(0,len(proposals),16):
   atlas=Image.new('RGB',(256,256),(16,16,16));draw=ImageDraw.Draw(atlas)
   for j,p in enumerate(proposals[start:start+16]):
    mask=np.asarray(p['mask'],dtype=bool)
    if mask.shape!=(256,256) or p['rgb_sha']!=array_sha(rgb) or p['mask_sha']!=array_sha(mask):raise ValueError('crop provenance mismatch')
    x1,y1,x2,y2=map(int,p['bbox']);pad=max(6,int(.2*max(x2-x1,y2-y1)));x1=max(0,x1-pad);y1=max(0,y1-pad);x2=min(255,x2+pad);y2=min(255,y2+pad)
    if x2<x1 or y2<y1:raise ValueError('crop bounds')
    patch=rgb[y1:y2+1,x1:x2+1].copy();inside=mask[y1:y2+1,x1:x2+1];patch[inside]=(patch[inside].astype(np.float32)*.65+np.array([255,60,30])*.35).astype(np.uint8)
    im=Image.fromarray(patch);im.thumbnail((62,50),Image.Resampling.LANCZOS);x=(j%4)*64;y=(j//4)*64;atlas.paste(im,(x+(64-im.width)//2,y+12));draw.rectangle((x,y,x+63,y+63),outline=(110,110,110));draw.rectangle((x+1,y+1,x+25,y+11),fill=(0,0,0));draw.text((x+2,y+1),str(p['mark']),fill=(255,255,255))
   result.append((name+f'_numbered_mask_crop_atlas_{start//16}',np.asarray(atlas)))
 return result
