"""Wrist displacement axes from the attested native public state orientation."""
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation
from xr1_wrist_candidate_overlay import QUAT_CAMERA_HAND_XYZW


def public_hand_rotvec(quaternion):
    """Exact native entry.quat_xyzw_to_axis_angle conversion, plus validation.

    Float32 rotation vector is the one carried in public_state14[3:6]. The
    server recomputes the basis from that already-attested state, never from
    an independently supplied wrist calibration or a simulator camera pose.
    """
    q = np.asarray(quaternion, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > .01:
        raise ValueError('relative_wrist_invalid_public_hand_quaternion')
    q = q / np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    sin_half = np.linalg.norm(q[:3])
    if sin_half < 1e-12:
        return np.zeros(3, np.float32)
    angle = 2*np.arctan2(sin_half, np.clip(q[3], -1., 1.))
    return (q[:3]/sin_half*angle).astype(np.float32)


def wrist_basis(rotvec):
    v = np.asarray(rotvec, dtype=np.float32)
    if v.shape != (3,) or not np.isfinite(v).all() or np.linalg.norm(v) > np.pi+1e-6:
        raise ValueError('relative_wrist_invalid_public_hand_rotvec')
    hand = Rotation.from_rotvec(v)
    mount = Rotation.from_quat(QUAT_CAMERA_HAND_XYZW)
    basis = (hand*mount).as_matrix() @ np.diag([1., 1., -1.])
    if not np.allclose(basis.T@basis, np.eye(3), atol=1e-8):
        raise ValueError('relative_wrist_invalid_camera_basis')
    record = {'frame': 'wrist_camera', 'parent': 'mobilebase0_support',
              'axes': ['current_wrist_image_right', 'current_wrist_image_up', 'away_from_current_wrist_camera_into_scene'],
              'hand_rotvec_base_rad_float32': v.tolist(),
              'camera_quat_hand_xyzw': QUAT_CAMERA_HAND_XYZW.tolist(),
              'basis_columns_in_base': basis.tolist(),
              'convention': 'MuJoCo +x right,+y up,-z forward; screen basis is left-handed',
              'source': 'public_state14[3:6] exact float32 native orientation and existing public wrist mount',
              'operation': 'rotate_displacement_only_no_origin_translation',
              'camera_pose_policy': 'fixed_at_current_observation'}
    record['sha256'] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return basis, record
