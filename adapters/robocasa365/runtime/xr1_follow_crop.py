"""Context crops of tracked policy images; contain no independent observations."""
import numpy as np
import cv2

def crop(image,pixel,half=48):
    try:
        im=np.asarray(image);p=np.asarray(pixel,dtype=float)
        if im.ndim!=3 or im.shape[2]!=3 or im.dtype!=np.uint8 or p.shape!=(2,) or not np.isfinite(p).all() or type(half) is not int or half<8 or not (0<=p[0]<im.shape[1] and 0<=p[1]<im.shape[0]):raise ValueError('invalid crop')
        x,y=np.rint(p).astype(int);x0=max(0,x-half);x1=min(im.shape[1],x+half);y0=max(0,y-half);y1=min(im.shape[0],y+half)
        if x1-x0<16 or y1-y0<16:raise ValueError('insufficient crop')
        return cv2.resize(im[y0:y1,x0:x1],(256,256),interpolation=cv2.INTER_LINEAR),{'box_xyxy':[int(x0),int(y0),int(x1),int(y1)],'source_pixel':p.tolist(),'scope':'resampled same image, not independent identity or grasp evidence'}
    except (TypeError,ValueError):return None,{'status':'unavailable','reason':'invalid_crop'}
