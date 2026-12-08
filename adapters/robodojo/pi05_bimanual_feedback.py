"""Policy-visible bimanual joint evidence; not contact or grasp truth."""
import numpy as np

_FIELDS = ("left_arm_joint_state", "left_ee_joint_state",
           "right_arm_joint_state", "right_ee_joint_state")

def summarize(state):
    result = {}
    for key in _FIELDS:
        value = state.get(key) if isinstance(state, dict) else None
        try:
            array = np.asarray(value, dtype=float)
            if array.ndim != 1 or not 1 <= array.size <= 16 or not np.isfinite(array).all():
                raise ValueError("invalid joint observation")
            result[key] = array.tolist()
        except (ValueError, TypeError, OverflowError):
            result[key] = None
    return result
