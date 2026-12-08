"""Fixed unmarked current-view magnification, independent of any candidate."""
import hashlib
import numpy as np
from PIL import Image

BOXES = ((0,0,127,127),(128,0,255,127),(0,128,127,255),(128,128,255,255))
LABELS = tuple('wrist_unmarked_tile_'+side for side in ('top_left','top_right','bottom_left','bottom_right'))
RULE = (
    '\nAdditional unmarked wrist tiles: Four fixed magnifications cover the ENTIRE current wrist image, '
    'without selecting an object or part. top_left is original inclusive box[0,0,127,127], '
    'top_right[128,0,255,127], bottom_left[0,128,127,255], bottom_right[128,128,255,255]. '
    'Each128x128 region is enlarged to256x256 by repeating original pixels; it supplies no new sensor detail. '
    'Use the original full views to associate parts with the task-relevant object/support and distinguish siblings; '
    'the tiles are unmarked identity evidence, not candidate paths or target labels. '
    'Wrist output axes still belong to the ORIGINAL full wrist view. All surface-region coordinates refer to '
    'the ORIGINAL256x256 views; map tile locations back to their stated original boxes. '
    'For a wrist tile coordinate(u,v), the original location is approximately(x0+u/2,y0+v/2). '
    'Depth/geometry fields remain aligned to the original full wrist image. Magnification does not verify identity, contact, IK or collision.'
)


def augment(prompt, image_inputs, wrist):
    raw=np.asarray(wrist)
    if raw.shape!=(256,256,3) or raw.dtype!=np.uint8:
        raise ValueError('unmarked_wrist_tile_source_contract')
    tiles=[]
    for label,(x0,y0,x1,y1) in zip(LABELS,BOXES):
        crop=raw[y0:y1+1,x0:x1+1].copy()
        tiles.append((label,np.asarray(Image.fromarray(crop).resize((256,256),Image.Resampling.NEAREST))))
    return prompt+RULE,list(image_inputs)+tiles,{'labels':list(LABELS),'original_inclusive_boxes':list(BOXES),
        'source_raw_sha256':hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest(),
        'scope':'Fixed current unmarked wrist pixels only; no candidate, target selection, history or new sensor.'}
