"""Metric public sensor-depth evidence; no target labels or simulator handles."""
import hashlib
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from xr1_relative_edit import nominal_path
from xr1_wrist_candidate_overlay import OFFSET_HAND_M, QUAT_CAMERA_HAND_XYZW, project_wrist

LOW_M, HIGH_M = .05, 3.
COLORS = np.array([[68, 1, 84], [59, 82, 139], [33, 145, 140], [94, 201, 98], [253, 231, 37]], dtype=float)


def preview(raw_depth, camera_clip, candidate, ee, hand_quat):
    raw = np.asarray(raw_depth); depth = np.asarray(raw_depth, dtype=float).squeeze()
    clip = np.asarray(camera_clip, dtype=float)
    if depth.shape != (256, 256) or clip.shape != (2,) or not np.isfinite(clip).all() or not 0 < clip[0] < clip[1]:
        raise ValueError('wrist_depth_preview_shape_or_clip')
    near, far = clip
    valid = np.isfinite(depth) & (depth >= 0) & (depth <= 1)
    metric = np.full((256, 256), np.nan)
    metric[valid] = near/(1-depth[valid]*(1-near/far))
    valid &= np.isfinite(metric) & (metric >= LOW_M) & (metric <= HIGH_M)
    intensity = np.zeros_like(metric)
    intensity[valid] = np.log(metric[valid]/LOW_M)/np.log(HIGH_M/LOW_M)
    colors = np.stack([np.interp(intensity, np.linspace(0, 1, len(COLORS)), COLORS[:, i]) for i in range(3)], axis=-1)
    colors[~valid] = 0
    image = Image.fromarray(np.rint(colors).astype(np.uint8)); draw = ImageDraw.Draw(image)
    # This is a separate derived image; all three source RGB views stay intact.
    draw.rectangle((0, 0, 255, 32), fill='black')
    draw.text((3, 2), 'WRIST depth(m), logarithmic; invalid black', fill='white')
    for index, distance in enumerate((.05, .1, .2, .5, 1., 3.)):
        t = np.log(distance/LOW_M)/np.log(HIGH_M/LOW_M)
        color = tuple(int(round(np.interp(t, np.linspace(0, 1, len(COLORS)), COLORS[:, i]))) for i in range(3))
        x = 3+index*42; draw.rectangle((x, 16, x+10, 26), fill=color)
        draw.text((x+12, 16), str(distance), fill='white')
    z = None; pixel = None
    if candidate is not None:
        endpoint = nominal_path(candidate, ee)[-1]
        camera = Rotation.from_quat(QUAT_CAMERA_HAND_XYZW).inv().apply(
            Rotation.from_quat(hand_quat).inv().apply(endpoint-np.asarray(ee)) - OFFSET_HAND_M)
        z = -float(camera[2]); pixel = project_wrist(endpoint, ee, hand_quat)
    if pixel is not None:
        x, y = pixel; draw.ellipse((x-4, y-4, x+4, y+4), outline='white', width=2)
        draw.text((min(x+5, 205), max(34, y-12)), '16', fill='white')
    metadata = {'source': 'current public video.robot0_eye_in_hand_depth',
                'raw_depth_sha256': hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest(),
                'clip_m': clip.tolist(), 'display_range_m': [LOW_M, HIGH_M], 'display_scale': 'logarithmic',
                'valid_pixels': int(valid.sum()), 'invalid_or_outside_display_range_pixels': int((~valid).sum()),
                'candidate16_nominal_camera_depth_m': z, 'candidate16_pixel_256': pixel,
                'scope': 'Observed first-surface camera depth versus nominal candidate depth, not a target point, hidden-surface depth, contact, identity, IK or scene collision certification.'}
    return np.asarray(image), metadata
