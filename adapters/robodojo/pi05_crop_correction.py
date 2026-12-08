"""Map a model-proposed 320px crop point to the original observation."""
import math

def correction_to_head(point, box):
    if not isinstance(point, (list,tuple)) or len(point)!=2 or any(type(x) not in (int,float) or not math.isfinite(x) or x<0 or x>=320 for x in point):
        return None
    x0,y0,x1,y1=box
    if not (x1>x0 and y1>y0):
        return None
    return [x0+float(point[0])*(x1-x0)/320, y0+float(point[1])*(y1-y0)/320]


def choose_correction(crop_point, head_point, box, width, height):
    """Crop coordinates take precedence; reject invalid full-image proposals."""
    crop = correction_to_head(crop_point, box)
    if crop is not None:
        return crop, "crop"
    if not isinstance(head_point, (tuple,list)) or len(head_point)!=2:
        return None, None
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in head_point):
        return None, None
    x,y=head_point
    if not (0 <= x < width and 0 <= y < height):
        return None, None
    return [float(x),float(y)], "head"
