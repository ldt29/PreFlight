"""Current-camera projection of the nominal candidate from public hand pose.

The camera is frozen at the observed pose for this preview. This is neither a
prediction of future wrist images nor an observed path/contact certificate.
Mount and intrinsics match the existing public wrist-depth range adapter.
"""
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from xr1_relative_edit import nominal_path

OFFSET_HAND_M = np.array([.05, 0., -.097])
QUAT_CAMERA_HAND_XYZW = np.array([.707107, .707107, 0., 0.])
FOCAL_PIXELS = 256 / (2 * math.tan(math.radians(75.) / 2))


def project_wrist(point, ee, hand_quat):
    point, ee, quat = (np.asarray(v, dtype=float) for v in (point, ee, hand_quat))
    if point.shape != (3,) or ee.shape != (3,) or quat.shape != (4,) or not all(
            np.isfinite(v).all() for v in (point, ee, quat)) or abs(np.linalg.norm(quat)-1) > .01:
        raise ValueError('wrist_preview_invalid_public_geometry')
    camera = Rotation.from_quat(QUAT_CAMERA_HAND_XYZW).inv().apply(
        Rotation.from_quat(quat).inv().apply(point-ee) - OFFSET_HAND_M)
    distance = -float(camera[2])
    if distance <= .02:
        return None
    uv = [128 + FOCAL_PIXELS*camera[0]/distance, 128 - FOCAL_PIXELS*camera[1]/distance]
    if not np.isfinite(uv).all() or any(v < 0 or v >= 256 for v in uv):
        return None
    return [float(v) for v in uv]


def overlay(rgb, candidate, ee, hand_quat):
    frame = np.asarray(rgb)
    if frame.shape != (256, 256, 3) or frame.dtype != np.uint8:
        raise ValueError('wrist_preview_image_contract')
    image = Image.fromarray(frame.copy()); draw = ImageDraw.Draw(image)
    previous = start = project_wrist(ee, ee, hand_quat)
    coordinates = []
    for index, point in enumerate(nominal_path(candidate, ee)):
        uv = project_wrist(point, ee, hand_quat)
        if uv is not None:
            if previous is not None:
                draw.line((*previous, *uv), fill=(255, 40, 40), width=2)
            if index in (3, 7, 11, 15):
                x, y = uv
                draw.ellipse((x-3, y-3, x+3, y+3), fill=(255, 40, 40), outline='white')
                draw.text((x+4, y-4), str(index+1), fill='white')
                coordinates.append({'candidate_step': index+1, 'pixel_256': uv})
        previous = uv
    if start is not None:
        x, y = start
        draw.line((x-4, y, x+4, y), fill='cyan', width=1)
        draw.line((x, y-4, x, y+4), fill='cyan', width=1)
    calibration = {'source': 'existing public wrist-depth adapter mount and75deg vertical FOV',
                   'offset_from_site_hand_m': OFFSET_HAND_M.tolist(),
                   'camera_quat_hand_xyzw': QUAT_CAMERA_HAND_XYZW.tolist(),
                   'current_ee_base_m': np.asarray(ee).tolist(),
                   'current_hand_quat_base_xyzw': np.asarray(hand_quat).tolist(),
                   'camera_pose_policy': 'fixed_at_current_observation',
                   'scope': 'Nominal command projection only; not future images, object identity, contact, IK or scene collision.'}
    return np.asarray(image), coordinates, calibration
