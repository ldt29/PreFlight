"""Bounded observation-only image evidence for one executed guided prefix."""
import io
import numpy as np
from PIL import Image

def eligible(use_feedback, chosen, guide):
    return bool(use_feedback is True and chosen == 0 and isinstance(guide,dict)
                and guide.get('active') is True and guide.get('selected_guidance') is True)

def encode(image):
    arr=np.asarray(image)
    if arr.shape!=(256,256,3) or arr.dtype!=np.uint8: raise ValueError('invalid wrist image')
    out=io.BytesIO();Image.fromarray(arr).save(out,format='PNG');return out.getvalue()

def image_pair(record):
    if not isinstance(record,dict):return []
    try:
        images=[]
        for key in ('before','after'):
            with Image.open(io.BytesIO(record[key])) as image:
                arr=np.asarray(image.convert('RGB')).copy()
            if arr.shape!=(256,256,3):return []
            images.append(('last_guidance_'+key+'_wrist',arr))
        return images
    except (KeyError,TypeError,ValueError,OSError):return []
