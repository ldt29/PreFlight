"""Magnify an initial review's current-image hypothesis without adding evidence."""
import math
import numpy as np
from PIL import Image


def current_hypothesis_crop(decision, images):
    """Return at most one crop, preferring wrist; decision coordinates are 192-grid."""
    if not isinstance(decision, dict):
        return []
    views = dict(images)
    for side in ('wrist', 'left', 'right'):
        point = decision.get(side + '_pixel')
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            continue
        try:
            xy = [float(v) * 256 / 192 for v in point]
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(v) and 0 <= v < 256 for v in xy):
            continue
        frame = np.asarray(views.get(side))
        if frame.shape != (256, 256, 3) or frame.dtype != np.uint8:
            continue
        x0 = max(0, min(160, int(round(xy[0])) - 48))
        y0 = max(0, min(160, int(round(xy[1])) - 48))
        crop = Image.fromarray(frame.copy()).crop((x0, y0, x0 + 96, y0 + 96))
        crop = crop.resize((384, 384), Image.Resampling.NEAREST)
        return [('focused_same_observation_' + side + '_crop', np.asarray(crop))]
    return []
