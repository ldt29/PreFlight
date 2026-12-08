"""One optional review of existing public evidence; never chooses an action.

Only an already schema/provenance-validated low-confidence approach edit is
eligible. Candidate-blind callers pass no candidate to this module.
"""
import copy
import hashlib
import json

import numpy as np
from PIL import Image

MARKER = '\nPublic region refinement of the same current observation: '
CROP_LABEL = 'nominated_region_unmarked_crop'


def evidence(images, depths, camera_clip, region, *, candidate=None, ee=None, hand_quat=None):
    side = region['camera']
    x0, y0, x1, y1 = region['box_xyxy']
    box = [max(0, x0-16), max(0, y0-16), min(255, x1+16), min(255, y1+16)]
    raw = np.asarray(images[side])
    crop = raw[box[1]:box[3]+1, box[0]:box[2]+1].copy()
    enlarged = np.asarray(Image.fromarray(crop).resize((256, 256), Image.Resampling.NEAREST))
    facts = {'original_nominated_region': copy.deepcopy(region), 'crop_camera': side,
             'crop_original_inclusive_box_xyxy': box, 'crop_resampling': 'nearest original pixels',
             'unmarked_source_raw_sha256': hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest(),
             'unmarked_crop_raw_sha256': hashlib.sha256(crop.tobytes()).hexdigest(),
             'scope': 'Magnified existing current pixels and public geometry only. Nominated part identity is unverified; no IK, collision, contact or object-effect claim.'}
    if side != 'wrist':
        facts['depth_summary'] = 'Unavailable for this nominated view in the reviewer tool; use current RGB comparisons.'
        return enlarged, facts
    depth = np.asarray(depths['wrist'], dtype=float).squeeze()[y0:y1+1, x0:x1+1]
    near, far = camera_clip
    valid = np.isfinite(depth) & (depth >= 0) & (depth <= 1)
    metric = np.full_like(depth, np.nan)
    metric[valid] = near/(1-depth[valid]*(1-near/far))
    valid &= np.isfinite(metric) & (metric >= .05) & (metric <= 3.)
    facts['depth_summary'] = {'pixels': int(depth.size), 'valid_pixels_005_to3m': int(valid.sum()),
                              'camera_depth_p10_median_p90_m': np.percentile(metric[valid], [10, 50, 90]).tolist() if valid.any() else None,
                              'scope': 'First visible surface depth, possibly robot/background/occluder; not target depth or identity certification.'}
    if candidate is not None:
        from xr1_public_edit_fields import fields
        from xr1_relative_edit import AXES, BINS_CM
        delta, available, _ = fields(depths['wrist'], camera_clip, candidate, ee, hand_quat)
        values = delta[y0:y1+1, x0:x1+1][available[y0:y1+1, x0:x1+1]]
        if len(values):
            largest = np.max(np.abs(values), axis=1)
            scale = np.divide(5., largest, out=np.ones_like(largest), where=largest > 5.)
            bounded = values*scale[:, None]
            bins = np.asarray(sorted(BINS_CM, key=lambda value: (abs(value), value)))
            rounded = bins[np.argmin(np.abs(bounded[..., None]-bins), axis=-1)]
            facts['candidate_relative_field_readback'] = {
                'valid_pixels': len(values), 'frame': 'wrist_camera',
                'coarse_bin_counts_per_axis': {axis: {str(value): int(np.sum(rounded[:, i] == value)) for value in BINS_CM} for i, axis in enumerate(AXES)},
                'scope': 'The same uniformly rescaled stand-off fields at ALL pixels inside the nominated box. Mixed surfaces may dominate. These counts do not identify the required part or prescribe an action.'}
        else:
            facts['candidate_relative_field_readback'] = {'valid_pixels': 0, 'scope': 'No available field evidence in the nominated box.'}
    return enlarged, facts


def refine(planner, answer, prompt, image_inputs, response_fields, images, depths,
           camera_clip, *, candidate=None, ee=None, hand_quat=None):
    eligible = (answer['edit'] == 'edit' and answer['phase'] == 'approach'
                and answer['identity_status'] != 'contradicted'
                and answer['confidence'] < .6 and answer['surface_region'] is not None)
    receipt = {'eligible': eligible, 'performed': False, 'scope': 'At most one additional review, unchanged episode attempt/token caps and per-attempt timeout. Confidence threshold is unchanged.'}
    if not eligible:
        return answer, receipt
    snapshot = planner.budget_snapshot()
    if snapshot['episode_attempts_remaining'] <= 0 or snapshot.get('shared_run_attempts_remaining_snapshot') == 0:
        return answer, dict(receipt, reason='existing_budget_exhausted')
    crop, facts = evidence(images, depths, camera_clip, answer['surface_region'],
                           candidate=candidate, ee=ee, hand_quat=hand_quat)
    followup = (prompt + MARKER +
                'Inspect the added unmarked magnified crop and public tool readback alongside the original current views. '
                'The crop is from the original camera and retains that camera orientation; all output region coordinates still refer to the original256x256 views, not the crop. '
                'Reconsider which visible part belongs to the task-relevant object or support, distinguishing sibling controls. '
                'You may revise your proposal or provide a concrete observable veto under the unchanged schema. '
                'Do not raise confidence merely because a second review was requested. Confidence remains uncalibrated. '
                'The host still uses its existing threshold and all frame, identity, grasp, displacement and approach guards. '
                'Tool evidence is descriptive; choose your own coarse edit, never an absolute3D target or numeric joints.\n'
                'First response to reconsider: ' + json.dumps(answer, allow_nan=False) + '\n'
                'Current public region evidence: ' + json.dumps(facts, allow_nan=False))
    final = planner.call(followup, list(image_inputs) + [(CROP_LABEL, crop)], response_fields)
    receipt.update(performed=True, initial_response=copy.deepcopy(answer), public_evidence=facts,
                   crop_raw_sha256=hashlib.sha256(np.ascontiguousarray(crop).tobytes()).hexdigest())
    return final, receipt
