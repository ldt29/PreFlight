"""Task-agnostic G1 approach reference; semantic point stays authoritative.

No action/phase/identity verdict or solver. The native-height alternative is a
new calibrated HOW profile, not a claim of exact height preservation.
"""
import numpy as np

PROFILES = ('semantic', 'native_height')


def validate_profile(profile, axes):
    if profile not in PROFILES or axes not in ('xyz', 'xy'):
        raise ValueError('registered point target profile/axes required')
    if profile == 'native_height' and axes != 'xyz':
        raise ValueError('native-height reference requires XYZ point cost')
    return profile


def target(point, native_world_path, anchor, *, profile='semantic', axes='xyz'):
    validate_profile(profile, axes)
    point = np.asarray(point, float)
    path = np.asarray(native_world_path, float)
    if (point.shape != (3,) or path.ndim != 2 or path.shape[1] != 3
            or type(anchor) is not int or not 0 <= anchor < len(path)
            or not np.isfinite(point).all() or not np.isfinite(path).all()):
        raise ValueError('current finite world point/native cost anchor required')
    result = point.copy()
    if profile == 'native_height':
        result[2] = path[anchor, 2]
    return result
