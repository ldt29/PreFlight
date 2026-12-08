# Preserve the final commanded waypoint for observation-only feedback.
import numpy as np

def metadata(detail):
 points=np.asarray(detail.get("waypoints_m"),dtype=float)
 if points.ndim!=2 or points.shape[1:]!=(3,) or not 1<=len(points)<=3 or not np.isfinite(points).all():raise ValueError("invalid_waypoint_feedback")
 return {"target":points[-1].tolist(),"target_scope":"final commanded waypoint in base frame; not object position or success"}
