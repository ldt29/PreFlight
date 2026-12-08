"""AGP wrist-RGB pad-gap evidence for RoboDojo, never grasp truth."""
import sys
from pathlib import Path
import numpy as np


def review_wrists(views, estimate=None):
    if estimate is None:
        sys.path.insert(0, str(Path(__file__).parent / "agp_gap_vendor"))
        try:
            from agp_core.visual_gap import estimate
        except Exception as exc:
            return {arm: {"gap_mm": None, "quality": "unavailable", "error": type(exc).__name__} for arm in ("left", "right")}
    result = {}
    for arm in ("left", "right"):
        try:
            view = views.get("cam_" + arm + "_wrist")
            image = view.get("color", view.get("rgb")) if isinstance(view, dict) else view
            if image is None:
                raise ValueError("missing wrist image")
            value = estimate(np.asarray(image))
            gap = float(value["pad_gap_m"])
            if not np.isfinite(gap) or not 0 <= gap <= .1:
                raise ValueError("invalid estimated gap")
            quality = value.get("quality")
            if quality not in ("ok", "low"):
                raise ValueError("invalid quality")
            result[arm] = {"gap_mm": round(gap * 1000, 2), "quality": quality,
                           "source": "AGP wrist RGB silhouette estimate"}
        except Exception as exc:
            result[arm] = {"gap_mm": None, "quality": "unavailable", "error": type(exc).__name__}
    return result
