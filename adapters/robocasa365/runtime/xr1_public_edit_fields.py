"""Dense public sensor-geometry priors, without object labels or private state.

Every visible surface pixel receives a candidate-relative stand-off correction.
The reviewer still identifies the intended part and chooses its coarse edit.
These fields are neither a motion planner nor a clearance/contact certificate.
"""
import hashlib
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from xr1_relative_edit import AXES, BINS_CM, candidate_hash, nominal_path
from xr1_relative_frame import public_hand_rotvec, wrist_basis
from xr1_relative_phase import STANDOFF_M
from xr1_wrist_candidate_overlay import FOCAL_PIXELS, OFFSET_HAND_M, QUAT_CAMERA_HAND_XYZW, project_wrist

COLORS = np.array([[49, 54, 149], [69, 117, 180], [116, 173, 209], [171, 217, 233],
                   [250, 250, 250], [253, 219, 199], [244, 165, 130], [214, 96, 77], [178, 24, 43]], dtype=np.uint8)


def fields(raw_depth, camera_clip, candidate, ee, hand_quat):
    raw = np.asarray(raw_depth); depth = np.asarray(raw_depth, dtype=float).squeeze()
    clip = np.asarray(camera_clip, dtype=float); start = np.asarray(ee, dtype=float)
    if depth.shape != (256, 256) or clip.shape != (2,) or not np.isfinite(clip).all() or not 0 < clip[0] < clip[1]:
        raise ValueError('public_edit_field_depth_contract')
    endpoint = nominal_path(candidate, start)[-1]
    basis, calibration = wrist_basis(public_hand_rotvec(hand_quat))
    valid = np.isfinite(depth) & (depth >= 0) & (depth <= 1)
    near, far = clip
    metric = np.zeros_like(depth)
    metric[valid] = near/(1-depth[valid]*(1-near/far))
    valid &= np.isfinite(metric) & (metric >= .05) & (metric <= 3.)
    yy, xx = np.meshgrid(np.arange(256), np.arange(256), indexing='ij')
    rays = np.stack([(xx-128)*metric/FOCAL_PIXELS, -(yy-128)*metric/FOCAL_PIXELS, -metric], axis=-1)
    camera_to_hand = Rotation.from_quat(QUAT_CAMERA_HAND_XYZW)
    points = Rotation.from_quat(hand_quat).apply(
        camera_to_hand.apply(rays.reshape(-1, 3))+OFFSET_HAND_M).reshape(256, 256, 3)+start
    distance = np.linalg.norm(points-start, axis=-1)
    valid &= np.isfinite(distance) & (distance > STANDOFF_M)
    scale = np.divide(STANDOFF_M, distance, out=np.zeros_like(distance), where=distance > 0)
    # The same generic phase stand-off is used for EVERY observed surface;
    # no selected target, object identity or task-specific action is supplied.
    goal = points+(start-points)*scale[..., None]
    delta_cm = (goal-endpoint)@basis*100
    delta_cm[~valid] = 0
    metadata = {'frame': 'wrist_camera', 'standoff_m': STANDOFF_M,
                'candidate_ref': candidate_hash(candidate), 'frame_calibration_ref': calibration['sha256'],
                'raw_depth_sha256': hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest(),
                'valid_surface_pixels': int(valid.sum()), 'unavailable_or_within_standoff_pixels': int((~valid).sum()),
                'saturated_beyond5cm': {axis: int(((np.abs(delta_cm[..., i]) > 5)&valid).sum()) for i, axis in enumerate(AXES)},
                'definition': 'For each current public-depth surface pixel:surface+.15*(EE-surface)/range minus native candidate16 endpoint, rotated into current wrist axes. No semantic target/part selection.',
                'scope': 'Public nominal geometry prior only, not identity, grasp/contact, actual motion, traversability, independent IK or scene collision.'}
    return delta_cm, valid, metadata


def previews(rgb, raw_depth, camera_clip, candidate, ee, hand_quat):
    image = np.asarray(rgb)
    if image.shape != (256, 256, 3) or image.dtype != np.uint8:
        raise ValueError('public_edit_field_rgb_contract')
    delta, valid, metadata = fields(raw_depth, camera_clip, candidate, ee, hand_quat)
    largest = np.max(np.abs(delta), axis=-1)
    scale = np.divide(5., largest, out=np.ones_like(largest), where=largest > 5.)
    bounded = delta*scale[..., None]
    metadata.update(display_policy='Uniformly rescale each3Dvector if anyaxis exceeds5cm, then nearestcoarsebin; preserve direction before quantization.',
                    direction_preserving_rescaled_pixels=int(((scale < 1)&valid).sum()),
                    minimum_display_vector_scale=float(np.min(scale[valid])) if valid.any() else None)
    ordered_bins = np.asarray(sorted(BINS_CM, key=lambda b: (abs(b), b)))
    endpoint = project_wrist(nominal_path(candidate, ee)[-1], ee, hand_quat)
    result = []
    for index, axis in enumerate(AXES):
        closest = ordered_bins[np.argmin(np.abs(bounded[..., index, None]-ordered_bins), axis=-1)]
        color = COLORS[np.searchsorted(np.asarray(BINS_CM), closest)]
        pixels = np.rint(.75*color+.25*image).astype(np.uint8)
        pixels[~valid] = [50, 50, 50]
        overlay = Image.fromarray(pixels); draw = ImageDraw.Draw(overlay)
        draw.rectangle((0, 0, 255, 33), fill='black')
        draw.text((3, 2), axis.upper()+' stand-off edit from candidate16 (cm)', fill='white')
        for i, value in enumerate(BINS_CM):
            x = 2+i*28; draw.rectangle((x, 17, x+8, 27), fill=tuple(int(c) for c in COLORS[i]))
            draw.text((x+10, 16), str(value), fill='white')
        if endpoint is not None:
            x, y = endpoint; draw.ellipse((x-3, y-3, x+3, y+3), outline='white', width=1)
        result.append(('wrist_relative_'+axis+'_field', np.asarray(overlay)))
    return result, metadata
