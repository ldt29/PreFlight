"""Native XR1 RGB-D boundary prepared for the shared framework adapter.

Only explicit public sensor arrays and declared camera calibration enter here.
No environment handle, task scorer, object poses or decision policy is accepted.
Camera output uses optical +X right, +Y down, +Z forward in public world axes.
"""
from dataclasses import dataclass
import hashlib
import json
import math
import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = {'left': 'video.robot0_agentview_left',
           'right': 'video.robot0_agentview_right',
           'wrist': 'video.robot0_eye_in_hand'}
STEREO = {
    'left': ([-.5, .35, 1.05], [.55623853, .29935253, -.37678665, -.6775092]),
    'right': ([-.5, -.35, 1.05], [.6775091886520386, .3767866790294647,
                                -.2993525564670563, -.55623859167099]),
}
WRIST_OFFSET_HAND_M = [.05, 0., -.097]
WRIST_QUAT_HAND_XYZW = [.707107, .707107, 0., 0.]
CALIBRATION_SOURCE = 'CAM_CONFIGS DEFAULT; existing public XR1 wrist mount'


def array_sha(value):
    a = np.ascontiguousarray(value)
    return hashlib.sha256(str((a.dtype.str, a.shape)).encode()+a.tobytes()).hexdigest()


def vector(value, size):
    a = np.asarray(value, dtype=float)
    if a.shape != (size,) or not np.isfinite(a).all():
        raise ValueError('invalid public robot vector')
    return a


def transform(position, quaternion_xyzw):
    p, q = vector(position, 3), vector(quaternion_xyzw, 4)
    if abs(np.linalg.norm(q)-1) > .01:
        raise ValueError('invalid public quaternion')
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(q).as_matrix()
    t[:3, 3] = p
    return t


def metric_depth(raw, clip_m):
    """Convert native normalized OpenGL depth to positive optical-axis meters.

    API unavailable/nonfinite/out-of-range values stay NaN, without interpolation.
    The sensor interface does not discard valid distant pixels based on a display
    range or make object/identity claims about the observed first surface.
    """
    near, far = vector(clip_m, 2)
    if not 0 < near < far:
        raise ValueError('invalid public depth clipping calibration')
    z = np.asarray(raw, dtype=float)
    if z.shape == (256, 256, 1):
        z = z[..., 0]
    if z.shape != (256, 256):
        raise ValueError('invalid native depth shape')
    valid = np.isfinite(z) & (z >= 0) & (z <= 1)
    result = np.full(z.shape, np.nan, dtype=np.float64)
    result[valid] = near/(1-z[valid]*(1-near/far))
    result[~np.isfinite(result) | (result <= 0)] = np.nan
    return result


@dataclass(frozen=True)
class NativeSensorPacket:
    cameras: tuple
    ee_world: np.ndarray
    gripper: np.ndarray
    robot_ref: str
    source_hashes: dict
    world_from_base: np.ndarray
    ee_base: np.ndarray
    # Gripper is observed signed-finger separation in meters, not grasp evidence.


def capture(public_obs, *, clip_m):
    """Read only allowlisted policy-visible RGB, API depth and robot state.

    Extra keys in a benchmark observation are never copied or hashed. The
    caller keeps the original policy observation/history untouched.
    """
    state_keys = ('state.end_effector_position_relative',
                  'state.end_effector_rotation_relative', 'state.gripper_qpos',
                  'state.base_position', 'state.base_rotation')
    state = {k: np.array(public_obs[k], copy=True) for k in state_keys}
    ee = vector(state[state_keys[0]], 3)
    hand = transform(ee, state[state_keys[1]])
    base = transform(state[state_keys[3]], state[state_keys[4]])
    fingers = vector(state[state_keys[2]], 2)
    hashes = {k: array_sha(v) for k, v in state.items()}
    optical = np.diag([1., -1., -1., 1.])
    cameras = []
    for name, key in CAMERAS.items():
        rgb = np.array(public_obs[key], copy=True)
        if rgb.dtype != np.uint8 or rgb.shape != (256, 256, 3):
            raise ValueError('invalid native policy RGB')
        hashes[key] = array_sha(rgb)
        if name == 'wrist':
            base_camera = hand @ transform(WRIST_OFFSET_HAND_M, WRIST_QUAT_HAND_XYZW)
            fovy = 75.
        else:
            position, wxyz = STEREO[name]
            base_camera = transform(position, [*wxyz[1:], wxyz[0]])
            fovy = 60.
        focal = 256/(2*math.tan(math.radians(fovy)/2))
        intrinsics = np.array([[focal, 0., 128.], [0., focal, 128.], [0., 0., 1.]])
        world_camera = base @ base_camera @ optical
        depth_key = key+'_depth'
        raw = public_obs.get(depth_key)
        depth = metric_depth(raw, clip_m) if raw is not None else None
        if raw is not None:
            hashes[depth_key] = array_sha(raw)
        calibration = {'source': CALIBRATION_SOURCE, 'camera': name,
                       'intrinsics': intrinsics.tolist(),
                       'world_from_camera': world_camera.tolist(),
                       'clip_m': list(map(float, clip_m)),
                       'camera_axes': 'optical x-right y-down z-forward',
                       'world_frame': 'public state.base_position/base_rotation frame'}
        calibration_ref = hashlib.sha256(json.dumps(calibration, sort_keys=True).encode()).hexdigest()
        cameras.append({'name': name, 'rgb': rgb, 'intrinsics': intrinsics,
                        'world_from_camera': world_camera,
                        'calibration_ref': calibration_ref, 'depth_m': depth,
                        'depth_source': depth_key+'; native camera API normalized OpenGL depth'
                                        if depth is not None else None})
    robot_ref = hashlib.sha256(json.dumps({k: hashes[k] for k in state_keys}, sort_keys=True).encode()).hexdigest()
    ee_world = (base[:3, :3] @ ee + base[:3, 3])[None, :]
    return NativeSensorPacket(tuple(cameras), ee_world,
                              np.array([abs(fingers[0]-fingers[1])]), robot_ref,
                              hashes, base, ee.copy())
