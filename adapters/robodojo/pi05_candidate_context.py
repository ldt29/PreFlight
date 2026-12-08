"""Mark alternative detector hypotheses without asserting role or identity."""
import math
from PIL import ImageDraw

def mark_alternatives(image, candidates, selected_xy):
    draw = ImageDraw.Draw(image)
    annotations = []
    try:
        sx, sy = (float(v) for v in selected_xy)
        if not all(math.isfinite(v) for v in (sx, sy)):
            raise ValueError
    except (TypeError, ValueError):
        return annotations
    for index, candidate in enumerate(candidates[:20]):
        try:
            x, y = (float(v) for v in candidate["point_xy"])
            if not all(math.isfinite(v) for v in (x, y)) or not (0 <= x < image.width and 0 <= y < image.height):
                continue
        except (KeyError, TypeError, ValueError):
            continue
        if math.hypot(x-sx, y-sy) < 12:
            continue
        # Leave the candidate center unobscured and avoid treating the label as identity.
        draw.ellipse((x-8,y-8,x+8,y+8),outline="magenta",width=2)
        draw.text((min(image.width-24,x+9),max(0,y-14)),str(index),fill="magenta",stroke_width=1,stroke_fill="black")
        annotations.append({"candidate_index": index, "point_xy": [x,y]})
    return annotations
