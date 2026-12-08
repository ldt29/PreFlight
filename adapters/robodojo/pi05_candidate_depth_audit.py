"""Observation-only multi-candidate depth audit; never selects a target."""
import numpy as np
from pi05_depth_geometry import depth_target

def audit_candidates(candidates, depth, intrinsic, world_to_cv, reference=None):
    ref = None if reference is None else np.asarray(reference, dtype=float)
    if ref is not None and (ref.shape != (3,) or not np.isfinite(ref).all()):
        ref = None
    entries = []
    for index, candidate in enumerate(candidates[:20]):
        entry = {"index": index, "label": str(candidate.get("label", ""))[:80],
                 "is_target": candidate.get("is_target") is True,
                 "point_xy": candidate.get("point_xy")}
        try:
            value = depth_target(depth, candidate.get("point_xy"), intrinsic, world_to_cv)
            point = np.asarray(value["world_xyz"], dtype=float)
            entry.update(world_xyz=point.tolist(), spread_m=float(value["spread_m"]),
                         distance_to_previous_m=None if ref is None else float(np.linalg.norm(point-ref)), error=None)
        except (TypeError, ValueError, KeyError, IndexError, np.linalg.LinAlgError) as error:
            entry.update(world_xyz=None, spread_m=None, distance_to_previous_m=None, error=type(error).__name__)
        entries.append(entry)
    return {"scope":"diagnostic observations only; distance does not prove identity or safety", "candidates":entries}
