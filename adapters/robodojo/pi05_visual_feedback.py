"""Compose only policy-visible before/after images for the simulation agent."""
import io
import numpy as np
from PIL import Image, ImageDraw

def compose(current_marked, current_crop, previous_rgb, wrist_images=None, previous_box=None, previous_wrists=None):
    current_marked=current_marked.convert("RGB");current_crop=current_crop.convert("RGB")
    panel=Image.new("RGB",(current_marked.width+640,max(current_marked.height,320)+24),"black")
    panel.paste(current_marked,(0,24));panel.paste(current_crop,(current_marked.width,24))
    draw=ImageDraw.Draw(panel)
    draw.text((4,4),"current + candidate",fill="white")
    draw.text((current_marked.width+4,4),"current target crop",fill="white")
    previous_available=previous_rgb is not None
    draw.text((current_marked.width+324,4),"previous observation" if previous_available else "no previous observation",fill="white")
    if previous_available:
        arr=np.asarray(previous_rgb)
        if arr.dtype!=np.uint8 or arr.ndim!=3 or arr.shape[-1]!=3:raise ValueError("invalid previous RGB")
        old=Image.fromarray(arr).convert("RGB");old.thumbnail((320,320),Image.Resampling.LANCZOS)
        panel.paste(old,(current_marked.width+320,24))
    if wrist_images:
        top=panel.height
        extended=Image.new("RGB",(panel.width,panel.height+264),"black")
        extended.paste(panel,(0,0));draw=ImageDraw.Draw(extended)
        for i,name in enumerate(("left","right")):
            draw.text((i*320+4,top+4),name+" wrist (current)",fill="white")
            frame=wrist_images.get(name)
            if frame is None:continue
            arr=np.asarray(frame)
            if arr.dtype!=np.uint8 or arr.ndim!=3 or arr.shape[-1]!=3:raise ValueError("invalid wrist RGB")
            view=Image.fromarray(arr);view.thumbnail((320,240),Image.Resampling.LANCZOS)
            extended.paste(view,(i*320,top+24))
        if previous_available and previous_box is not None:
            if not isinstance(previous_box,(list,tuple)) or len(previous_box)!=4:
                raise ValueError("invalid previous crop box")
            x0,y0,x1,y1=previous_box
            h,w=np.asarray(previous_rgb).shape[:2]
            if any(type(v) is not int for v in previous_box) or not (0<=x0<x1<=w and 0<=y0<y1<=h):
                raise ValueError("previous crop out of bounds")
            draw.text((644,top+4),"previous same image region",fill="white")
            patch=Image.fromarray(np.asarray(previous_rgb)).crop((x0,y0,x1,y1)).resize((240,240),Image.Resampling.NEAREST)
            extended.paste(patch,(640,top+24))
        panel=extended
    if previous_wrists:
        top=panel.height
        extended=Image.new("RGB",(panel.width,panel.height+264),"black")
        extended.paste(panel,(0,0));draw=ImageDraw.Draw(extended)
        for i,name in enumerate(("left","right")):
            draw.text((i*320+4,top+4),name+" wrist (previous)",fill="white")
            frame=previous_wrists.get(name)
            if frame is None:continue
            arr=np.asarray(frame)
            if arr.dtype!=np.uint8 or arr.ndim!=3 or arr.shape[-1]!=3:raise ValueError("invalid previous wrist RGB")
            view=Image.fromarray(arr);view.thumbnail((320,240),Image.Resampling.LANCZOS)
            extended.paste(view,(i*320,top+24))
        panel=extended
    out=io.BytesIO();panel.save(out,format="PNG")
    return out.getvalue(),previous_available


def snapshot_wrists(vision):
    """Copy policy-visible wrist RGB; missing/invalid views remain unavailable."""
    result={}
    for side in ("left","right"):
        source=vision.get("cam_"+side+"_wrist")
        frame=source.get("color",source.get("rgb")) if isinstance(source,dict) else source
        if frame is None:continue
        arr=np.asarray(frame)
        if arr.dtype==np.uint8 and arr.ndim==3 and arr.shape[-1]==3:result[side]=arr.copy()
    return result
