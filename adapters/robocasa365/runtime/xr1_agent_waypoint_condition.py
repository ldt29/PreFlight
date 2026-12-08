"""Convert model/tool waypoints to differentiable XR1 flow guidance.

Only coordinate, freshness, and displacement checks are made. A point passing
this contract is not evidence of IK reachability, collision clearance, or grasp.
"""
import numpy as np
import torch
from guide_conditioning import Condition
from xr1_ee_decoder import decode_ee_path


def build(proposal, ee_base_m, *, observation_id, current_observation_id, horizon=16, execution_horizon=None, gain=.22019056029085984, max_segment_m=.20, max_total_m=.30):
    if not isinstance(proposal, dict) or proposal.get("frame") != "base" or proposal.get("gripper") != "keep":
        raise ValueError("frame_or_gripper_contract")
    if not isinstance(observation_id, str) or not observation_id or observation_id != current_observation_id:
        raise ValueError("stale_observation")
    start = np.asarray(ee_base_m, dtype=float)
    points = np.asarray(proposal.get("waypoints"), dtype=float)
    if start.shape != (3,) or points.ndim != 2 or points.shape[1:] != (3,) or not 1 <= len(points) <= 3:
        raise ValueError("invalid_shape_or_abstention")
    if not np.isfinite(start).all() or not np.isfinite(points).all() or not 0 < gain <= 1 or horizon < len(points):
        raise ValueError("invalid_geometry_or_time")
    segments = np.linalg.norm(np.diff(np.vstack([start, points]), axis=0), axis=1)
    if (segments > max_segment_m).any() or segments.sum() > max_total_m:
        raise ValueError("displacement_bound")
    if execution_horizon is None:
        execution_horizon = horizon
    if isinstance(execution_horizon, bool) or not isinstance(execution_horizon, int) or not len(points) <= execution_horizon <= horizon:
        raise ValueError("invalid_execution_horizon")
    indices = np.linspace(0, execution_horizon - 1, len(points) + 1, dtype=int)[1:].tolist()
    def selected_path(clean):
        if clean.shape[-2] != horizon:
            raise ValueError("unexpected_horizon")
        path = decode_ee_path(clean, start, 0., 1., gain)
        selected = path[..., indices, :]
        return selected.reshape(*selected.shape[:-2], 1, 3 * len(points))
    goal_weight = 40.0 if execution_horizon <= 4 else 4.0
    condition = Condition(target=torch.tensor(points.reshape(-1), dtype=torch.float32), path=selected_path, goal_weight=goal_weight)
    return condition, {"frame":"base", "observation_id":observation_id, "indices":indices, "execution_horizon":execution_horizon, "goal_weight":goal_weight, "waypoints_m":points.tolist(), "max_segment_m":float(segments.max()), "nominal_gain":gain, "scope":"nominal decoded EE targets only; no contact, reachability, collision or outcome guarantee"}
