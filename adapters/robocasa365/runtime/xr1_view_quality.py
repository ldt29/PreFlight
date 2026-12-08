"""Conservative diagnostic for obviously invalid simultaneous camera frames."""
import numpy as np

def inspect_views(images):
    arrays = {}
    reasons = []
    for name in ("left", "right", "wrist"):
        if name not in images:
            reasons.append("missing:" + name); continue
        a = np.asarray(images[name])
        if a.ndim != 3 or a.shape[-1] != 3 or min(a.shape[:2]) < 16 or not np.issubdtype(a.dtype, np.number) or not np.isfinite(a).all():
            reasons.append("invalid:" + name); continue
        if not np.issubdtype(a.dtype, np.integer) or a.min() < 0 or a.max() > 255:
            reasons.append("unsupported_pixels:" + name); continue
        arrays[name] = a
        if np.mean(a > 10) < .01:
            reasons.append("near_black:" + name)
    for first, second in (("left", "right"), ("left", "wrist"), ("right", "wrist")):
        if first in arrays and second in arrays and arrays[first].shape == arrays[second].shape:
            if np.mean(arrays[first] == arrays[second]) > .99:
                reasons.append("near_duplicate:" + first + ":" + second)
    return {"ok": not reasons, "reasons": reasons}
