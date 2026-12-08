"""Candidate-relative XYZ edits from public camera calibration only.

No object state, absolute model target, evaluator, robot IK or collision model.
The decoded path is a calibrated nominal command proxy, never achieved motion.
"""
import hashlib
import json
import numpy as np
from scipy.spatial.transform import Rotation

GAIN = .05 * .22019056029085984
BINS_CM = (-5, -3, -2, -1, 0, 1, 2, 3, 5)
AXES = ('right', 'up', 'forward')
FIELDS = ('observation_ref', 'candidate_ref', 'edit', 'frame', 'offset_cm',
          'phase', 'target_role', 'part', 'identity_status', 'confidence',
          'surface_region', 'reason_category', 'reason_evidence',
          'expected_effect', 'recheck', 'veto_category', 'veto_evidence', 'expected_effect_scope')


def candidate_hash(candidate):
    a = np.asarray(candidate, dtype=np.float32)
    if a.shape != (16, 12) or not np.isfinite(a).all():
        raise ValueError('invalid_candidate')
    return hashlib.sha256(a.tobytes()).hexdigest()


def camera_basis():
    from core import STEREO
    pos, quat = STEREO['left']
    q = np.asarray([quat[1], quat[2], quat[3], quat[0]], dtype=float)
    if not np.isfinite(q).all() or abs(np.linalg.norm(q) - 1) > .01:
        raise ValueError('invalid_public_camera_rotation')
    basis = Rotation.from_quat(q).as_matrix() @ np.diag([1., 1., -1.])
    if not np.allclose(basis.T @ basis, np.eye(3), atol=1e-8):
        raise ValueError('invalid_camera_basis')
    record = {'frame': 'left_camera', 'parent': 'mobilebase0_support',
              'position_base_m': list(pos), 'quat_wxyz': list(quat),
              'axes': ['image_right', 'image_up', 'away_from_camera_into_scene'],
              'convention': 'MuJoCo +x right,+y up,-z forward; this screen basis is left-handed',
              'source': 'declared CAM_CONFIGS DEFAULT / core.STEREO; no simulator query',
              'basis_columns_in_base': basis.tolist()}
    record['sha256'] = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
    return basis, record


def parse(proposal, observation_ref, original_candidate, *, hand_rotvec_base_rad=None):
    if not isinstance(proposal, dict) or set(proposal) != set(FIELDS):
        raise ValueError('relative_schema')
    if proposal['observation_ref'] != observation_ref or proposal['candidate_ref'] != candidate_hash(original_candidate):
        raise ValueError('relative_provenance_mismatch')
    if proposal['frame'] not in ('left_camera', 'wrist_camera') or proposal['edit'] not in ('edit', 'no_edit'):
        raise ValueError('relative_frame_or_mode')
    bins = proposal['offset_cm']
    if not isinstance(bins, dict) or set(bins) != set(AXES):
        raise ValueError('relative_offset_axes')
    if any(type(bins[k]) is not int or bins[k] not in BINS_CM for k in AXES):
        raise ValueError('relative_offset_not_a_coarse_bin')
    nonzero = any(bins[k] != 0 for k in AXES)
    if nonzero != (proposal['edit'] == 'edit'):
        raise ValueError('relative_edit_and_offset_disagree')
    if proposal['phase'] not in ('approach', 'contact', 'grasp', 'transport', 'place', 'observe', 'unknown'):
        raise ValueError('relative_phase')
    if proposal['target_role'] not in ('interaction_target', 'grasp_object', 'place_target'):
        raise ValueError('relative_role')
    if proposal['identity_status'] not in ('consistent', 'uncertain', 'contradicted'):
        raise ValueError('relative_identity_status')
    if type(proposal['confidence']) not in (int, float) or not np.isfinite(proposal['confidence']) or not 0 <= proposal['confidence'] <= 1:
        raise ValueError('relative_confidence')
    for key in ('part', 'reason_evidence', 'expected_effect', 'recheck'):
        if not isinstance(proposal[key], str) or not proposal[key].strip():
            raise ValueError('relative_missing_' + key)
    allowed = ('current_visible_misalignment', 'candidate_on_target', 'target_not_visible',
               'identity_contradiction', 'phase_outside_scope')
    if proposal['reason_category'] not in allowed:
        raise ValueError('relative_reason_category')
    if proposal['edit'] == 'no_edit' and proposal['reason_category'] == 'current_visible_misalignment':
        raise ValueError('relative_no_edit_without_veto_or_scope_reason')
    if proposal['edit'] == 'edit' and (proposal['identity_status'] == 'contradicted' or proposal['phase'] != 'approach'):
        raise ValueError('relative_identity_or_phase_contradiction')
    from xr1_structured_evidence import validate
    actual_veto = proposal['edit'] == 'no_edit' and proposal['reason_category'] != 'phase_outside_scope'
    if actual_veto and proposal['veto_category'] != proposal['reason_category']:
        raise ValueError('relative_veto_category_disagrees')
    validate(proposal, observation_ref, original_candidate, True, actual_veto)
    region = proposal['surface_region']
    if region is not None:
        if not isinstance(region, dict) or set(region) != {'camera', 'box_xyxy'} or region['camera'] not in ('left', 'right', 'wrist'):
            raise ValueError('relative_surface_region_schema')
        box = region['box_xyxy']
        if not isinstance(box, list) or len(box) != 4 or any(type(x) is not int or not 0 <= x < 256 for x in box):
            raise ValueError('relative_region_pixels')
        if not 4 <= box[2] - box[0] <= 96 or not 4 <= box[3] - box[1] <= 96:
            raise ValueError('relative_region_extent')
    if proposal['frame'] == 'wrist_camera':
        from xr1_relative_frame import wrist_basis
        if hand_rotvec_base_rad is None:
            raise ValueError('relative_wrist_missing_attested_orientation')
        basis, calibration = wrist_basis(hand_rotvec_base_rad)
    else:
        basis, calibration = camera_basis()
    offset = basis @ (np.asarray([bins[k] for k in AXES], dtype=float) / 100.)
    if not np.isfinite(offset).all() or np.linalg.norm(offset) > np.sqrt(3) * .05 + 1e-10:
        raise ValueError('relative_displacement')
    return offset, calibration


def nominal_path(candidate, ee):
    a = np.asarray(candidate, dtype=float)
    x = np.asarray(ee, dtype=float)
    candidate_hash(a)
    if x.shape != (3,) or not np.isfinite(x).all():
        raise ValueError('relative_ee_state')
    return x + np.cumsum(np.clip(a[:, :3], -1, 1), axis=0) * GAIN


def target_action(candidate, ee, offset_base_m):
    """Smoothstep position ramp over16; first action and all non-XYZ stay native.

    The target is a request, not an executed action. Its decoder can saturate;
    requested and target-effective offsets are both recorded. Final sampled
    actions additionally require the unchanged0.1 normalized delta guard.
    """
    a = np.asarray(candidate, dtype=np.float32)
    candidate_hash(a)
    offset = np.asarray(offset_base_m, dtype=float)
    if offset.shape != (3,) or not np.isfinite(offset).all() or np.linalg.norm(offset) > np.sqrt(3) * .05 + 1e-10:
        raise ValueError('relative_displacement')
    phase = np.linspace(0., 1., 16)
    ramp = phase * phase * (3 - 2 * phase)
    positional_edit = ramp[:, None] * offset
    action_edit = np.diff(np.vstack([np.zeros(3), positional_edit]), axis=0) / GAIN
    target = a.copy()
    if np.any(offset):
        target[:, :3] = np.clip(a[:, :3].astype(float) + action_edit, -1, 1)
        target[0] = a[0]
    path = nominal_path(a, ee)
    target_path = nominal_path(target, ee)
    return target, {'candidate_sha256': candidate_hash(a), 'candidate': a.tolist(),
                    'requested_offset_base_m': offset.tolist(), 'ramp': ramp.tolist(),
                    'target_action': target.tolist(), 'target_action_sha256': candidate_hash(target),
                    'native_nominal_path_base_m': path.tolist(),
                    'desired_nominal_path_base_m': (path + positional_edit).tolist(),
                    'target_nominal_path_base_m': target_path.tolist(),
                    'target_effective_endpoint_offset_base_m': (target_path[-1] - path[-1]).tolist(),
                    'execution_horizon': 16, 'first_action_native_exact': bool(np.array_equal(target[0], a[0])),
                    'unaffected_dimensions_native_exact': bool(np.array_equal(target[:, 3:], a[:, 3:])),
                    'scope': 'Ramped candidate-relative normalized target and calibrated nominal path only; not physical motion, identity, contact, IK or collision proof'}


def condition(candidate, ee, offset_base_m):
    import torch
    from guide_conditioning import Condition
    from xr1_ee_decoder import decode_ee_path
    target, record = target_action(candidate, ee, offset_base_m)
    wanted = np.asarray(record['target_nominal_path_base_m'])
    def path(clean):
        decoded = decode_ee_path(clean, ee, 0., 1., .22019056029085984)
        return decoded.reshape(*decoded.shape[:-2], 1, 48)
    # Average16 metric path positions, retaining the prior4.0 per-goal scale.
    result = Condition(target=torch.tensor(wanted.reshape(-1), dtype=torch.float32),
                       path=path, goal_weight=4. / 16)
    record.update(sampler='G1', condition_family='relative_candidate_edit', goal_weight=4. / 16,
                  normalization='checkpoint identity verified by existing native adapter', response_gain=.22019056029085984)
    return result, record
