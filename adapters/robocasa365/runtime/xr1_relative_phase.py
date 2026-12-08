"""Range-only first-approach proxy from a nominated current visible RGBD region.

Region depth is not a guidance target or identity certificate. This is not a
scene-collision check: only the nominated target-region range is examined.
"""
import hashlib
import math
import numpy as np
from scipy.spatial.transform import Rotation
from xr1_relative_edit import nominal_path

STANDOFF_M = .15


def region_points(region, depths, camera_clip, ee, hand_quat):
    from core import STEREO
    side = region['camera']
    box = region['box_xyxy']
    x0, y0, x1, y1 = box
    if not 4 <= x1-x0 <= 96 or not 4 <= y1-y0 <= 96 or min(box) < 0 or max(box) >= 256:
        raise ValueError('relative_range_region_bounds')
    near, far = camera_clip
    if not np.isfinite([near, far]).all() or not 0 < near < far:
        raise ValueError('relative_range_clip')
    depth = np.asarray(depths[side], dtype=float).squeeze()
    if depth.shape != (256, 256):
        raise ValueError('relative_range_depth_shape')
    patch = depth[y0:y1+1, x0:x1+1]
    if not np.isfinite(patch).all() or np.any(patch < 0) or np.any(patch > 1):
        raise ValueError('relative_range_invalid_depth')
    metric = near / (1 - patch * (1 - near/far))
    if not np.isfinite(metric).all() or np.any(metric < .05) or np.any(metric > 3.):
        raise ValueError('relative_range_depth_outside_supported_interval')
    yy, xx = np.meshgrid(np.arange(y0, y1+1), np.arange(x0, x1+1), indexing='ij')
    fovy = 75. if side == 'wrist' else 60.
    f = 256 / (2 * math.tan(math.radians(fovy)/2))
    camera_points = np.stack([(xx-128)*metric/f, -(yy-128)*metric/f, -metric], axis=-1).reshape(-1, 3)
    if side in ('left', 'right'):
        position, q = STEREO[side]
        points = Rotation.from_quat([q[1], q[2], q[3], q[0]]).apply(camera_points) + np.asarray(position)
        mount = {'camera': side, 'source': 'public core.STEREO, mobilebase0_support parent'}
    elif side == 'wrist':
        q = np.asarray(hand_quat, dtype=float)
        if q.shape != (4,) or not np.isfinite(q).all() or abs(np.linalg.norm(q)-1) > .01:
            raise ValueError('relative_range_invalid_hand_rotation')
        hand = Rotation.from_quat(q)
        points = hand.apply(Rotation.from_quat([.707107, .707107, 0., 0.]).apply(camera_points) + [.05, 0., -.097]) + np.asarray(ee)
        mount = {'camera': side, 'source': 'existing verified public wrist mount',
                 'offset_from_site_hand_m': [.05, 0., -.097], 'camera_quat_hand_xyzw': [.707107, .707107, 0., 0.]}
    else:
        raise ValueError('relative_range_camera')
    return points, {'camera': side, 'box_xyxy': box, 'pixels': len(points),
                    'depth_sha256': hashlib.sha256(np.ascontiguousarray(depths[side]).tobytes()).hexdigest(),
                    'clip_m': [near, far], 'mount': mount,
                    'scope': 'All depth pixels of a model-nominated visible region; range proxy only, identity unverified, no scene collision/IK test'}


def minimum_range(start, path, points):
    vertices = np.vstack([start, path])
    a, b = vertices[:-1], vertices[1:]
    delta = b-a
    denom = np.sum(delta*delta, axis=1)
    t = np.divide(np.sum((points[:, None, :]-a[None, :, :])*delta[None, :, :], axis=-1),
                  denom[None, :], out=np.zeros((len(points), len(delta))), where=denom[None, :] > 0)
    closest = a[None, :, :] + np.clip(t, 0, 1)[:, :, None]*delta[None, :, :]
    return float(np.min(np.linalg.norm(closest-points[:, None, :], axis=-1)))


class RelativeApproachOnly:
    def __init__(self):
        self.stopped = None
        self.points_world = None
        self.target_role = None
        self.range_evidence = None

    def assess(self, ee, base, quat, candidate, *, closed=False, holding=False,
               phase=None, context=None, decision=None):
        row = {'standoff_m': STANDOFF_M, 'profile': 'relative_region_range_first_approach',
               'scope': 'Visible nominated region range proxy, not identity/contact/IK/collision proof'}
        x, origin, q, act = [np.asarray(v, dtype=float) for v in (ee, base, quat, candidate)]
        if x.shape != (3,) or origin.shape != (3,) or q.shape != (4,) or act.shape != (16, 12) or not all(np.isfinite(v).all() for v in (x, origin, q, act)) or abs(np.linalg.norm(q)-1) > .01:
            return dict(row, allowed=False, reason='invalid_public_geometry')
        intent = decision or {}
        if closed or holding or np.any(act[:, 6] >= .5) or phase == 'place' or intent.get('phase') in ('contact', 'grasp', 'transport', 'place'):
            self.stopped = self.stopped or 'closure_holding_or_contact_phase_observed'
        if intent.get('identity_status') == 'contradicted':
            self.stopped = self.stopped or 'identity_contradiction_observed'
        rotation = Rotation.from_quat(q)
        entry = (context or {}).get('entry') or {}
        if 'region_points_base_m' in entry:
            points = np.asarray(entry['region_points_base_m'], dtype=float)
            if points.ndim != 2 or points.shape[1:] != (3,) or not 25 <= len(points) <= 9409 or not np.isfinite(points).all():
                return dict(row, allowed=False, reason='invalid_range_region')
            role = entry.get('id')
            if self.target_role is not None and role != self.target_role:
                self.stopped = self.stopped or 'first_target_role_changed'
            self.target_role = role
            self.points_world = rotation.apply(points) + origin
            self.range_evidence = entry.get('range_evidence')
        if self.stopped is not None:
            return dict(row, allowed=False, reason=self.stopped)
        if self.points_world is None:
            return dict(row, allowed=False, reason='no_observed_target_region_range')
        points = rotation.inv().apply(self.points_world-origin)
        path = nominal_path(act, x)
        distance = float(np.min(np.linalg.norm(points-x, axis=-1)))
        clearance = minimum_range(x, path, points)
        progress = distance - float(np.min(np.linalg.norm(points-path[-1], axis=-1)))
        row.update(observed_minimum_region_range_m=distance, native_nominal_minimum_region_range_m=clearance,
                   native_nominal_progress_m=progress, range_evidence=self.range_evidence)
        if distance <= STANDOFF_M:
            self.stopped = 'observed_standoff_reached'
        elif clearance <= STANDOFF_M:
            self.stopped = 'native_candidate_enters_precontact_standoff'
        return dict(row, allowed=self.stopped is None and progress > 0,
                    reason=self.stopped or ('approaching_outside_standoff' if progress > 0 else 'candidate_not_approaching'))

    def selected_clear(self, actions, ee, base, quat):
        if self.stopped is not None or self.points_world is None:
            return False
        try:
            points = Rotation.from_quat(quat).inv().apply(self.points_world-np.asarray(base))
            return minimum_range(np.asarray(ee), nominal_path(actions, ee), points) > STANDOFF_M
        except (TypeError, ValueError, IndexError):
            return False
