"""Observation-only target point agreement gate; model judgment is not ground truth."""

def draw_target_crosshair(draw, x, y):
    for a,b in (((x-12,y),(x-4,y)),((x+4,y),(x+12,y)),((x,y-12),(x,y-4)),((x,y+4),(x,y+12))):
        draw.line((a,b), fill="black", width=5)
        draw.line((a,b), fill="white", width=2)

def target_point_supported(decision):
    return isinstance(decision, dict) and decision.get("target_point_on_target") is True


def mark_crop_point(crop, box, x, y):
    """Mark the identical source-image point in a resized crop without changing raw RGB."""
    from PIL import ImageDraw
    x0,y0,x1,y1=box
    if not (x1>x0 and y1>y0 and x0<=x<x1 and y0<=y<y1):
        raise ValueError("point outside crop")
    result=crop.copy()
    u=(x-x0)*result.width/(x1-x0);v=(y-y0)*result.height/(y1-y0)
    draw_target_crosshair(ImageDraw.Draw(result),u,v)
    return result
