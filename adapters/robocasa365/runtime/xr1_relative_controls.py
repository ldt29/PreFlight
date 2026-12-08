"""Strong candidate-blind relative control; candidate binding is host-only."""
import copy
import json

import numpy as np

from xr1_relative_edit import BINS_CM, FIELDS, candidate_hash, parse

BLIND_FIELDS = tuple(key for key in FIELDS if key != 'candidate_ref')


def request(planner, images, step, ee, candidate, instruction, *, hand_quat, depths,
            camera_clip, public_phase=None, feedback=None):
    from core import CAMERAS
    from xr1_waypoint_runtime import observation_id
    from xr1_relative_frame import public_hand_rotvec
    from xr1_wrist_depth_preview import preview
    source = {side: np.asarray(images[side]) for side in ('left', 'right', 'wrist')}
    if any(x.shape != (256, 256, 3) or x.dtype != np.uint8 for x in source.values()):
        raise ValueError('relative_current_view_contract')
    oid = observation_id({CAMERAS[k]: v for k, v in source.items()}, step)
    depth_image, depth_metadata = preview(depths['wrist'], camera_clip, None, ee, hand_quat)
    # Only independent current phase/grasp facts can reach this reviewer. Past
    # intervention range, actions, candidate geometry and trust stay host-side.
    facts = {key: (public_phase or {})[key] for key in
             ('commanded_closed', 'grasp_confirmed_by_motion', 'gripper_width_m', 'prior_phase_hypothesis')
             if key in (public_phase or {})}
    prompt = (
        'Supervise a frozen robot VLA using only current unmarked RGB views, current public wrist depth and robot facts. '
        'Task: ' + instruction + '\n'
        'This observation-only control hides the unexecuted VLA candidate and all intervention feedback. '
        'Propose a bounded relative approach correction by default from observable scene misalignment. '
        'The host adds it smoothly to the hidden native candidate, preserving its first action and non-XYZ dimensions; '
        'you cannot compare a candidate with a target or claim candidate_on_target. '
        'Do not output an absolute3D point, numeric joint values, or a candidate identifier. '
        'frame is wrist_camera: right is toward the RIGHT of the CURRENT unmarked wrist image, '
        'up toward its TOP, forward AWAY from this camera into the scene; negative reverses direction. '
        'Use integer centimeter bins ' + json.dumps(BINS_CM) + ' for right/up/forward. '
        'The host rotates this displacement using current public hand calibration without adding an origin. '
        'The wrist_metric_depth image shows CURRENT first-visible-surface camera depth in meters on the displayed logarithmic legend; '
        'black is invalid or outside0.05..3m. It has no candidate marker or candidate-relative field. '
        'Use visible surface geometry; do not invent depth direction from a2D pixel difference. '
        'Guidance is limited to first observable noncontact approach and stops at0.15m EE-to-nominated-region stand-off. '
        'Contact, operation, grasp, transport and place execute the VLA. No independent IK or scene-collision check exists. '
        'For the host range check, nominate a compact visible physical surface as surface_region={camera:left/right/wrist,box_xyxy:[x0,y0,x1,y1]} '
        'in the256x256 unmarked view, extent4..96pixels each axis; use null when not visible. This is not verified identity or clearance. '
        'phase is approach/contact/grasp/transport/place/observe/unknown; target_role is interaction_target/grasp_object/place_target. '
        'identity_status is consistent/uncertain/contradicted; confidence is an uncalibrated0..1 score. '
        'An edit requires nonzero bins, approach phase and no identity contradiction. '
        'edit is edit or no_edit. reason_category is current_visible_misalignment/target_not_visible/identity_contradiction/phase_outside_scope. '
        'A no_edit requires zero bins and concrete observable evidence for target_not_visible or identity_contradiction; '
        'phase_outside_scope is a host-scope hypothesis supported by current visible phase evidence. Bare uncertainty or age is not a veto. '
        'For an edit or phase_outside_scope, veto_category and veto_evidence are null. '
        'For an actual veto, veto_category equals reason_category and veto_evidence contains observation_ref, '
        'view (left/right/wrist/multiple_current_views), observed_feature and target_relation; both descriptions need at least four concrete words. '
        'identity_contradiction also requires contradicting_feature. Never infer holding from a closed command. '
        'part names the visible physical part. State concrete current evidence in reason_evidence. '
        'expected_effect and recheck are observable hypotheses and next-observation triggers, never evaluator success. '
        'expected_effect_scope is ee_approach_only or object_or_task_effect; EE motion alone supports only the former. '
        'Return only JSON with exactly these keys: ' + ','.join(BLIND_FIELDS) + '. '
        'Echo observation_ref=' + oid + '.\nCurrent public phase/gripper facts: ' + json.dumps(facts, allow_nan=False)
    )
    from xr1_part_association_rule import RULE
    prompt += RULE
    from xr1_wrist_tiles import augment
    prompt, model_images, tiles = augment(prompt, list(source.items()) + [('wrist_metric_depth', depth_image)], source['wrist'])
    from xr1_rgbd_sensor_interface import augment as augment_rgbd
    prompt, model_images, wide_depth = augment_rgbd(prompt, model_images, depths, camera_clip)
    raw = planner.call(prompt, model_images, BLIND_FIELDS)
    if not isinstance(raw, dict) or set(raw) != set(BLIND_FIELDS):
        raise ValueError('relative_blind_schema_or_candidate_leak')
    if raw.get('reason_category') == 'candidate_on_target' or raw.get('frame') != 'wrist_camera':
        raise ValueError('relative_blind_candidate_comparison_or_frame')
    answer = copy.deepcopy(raw)
    cid = candidate_hash(candidate)
    answer['candidate_ref'] = cid  # Never delivered to the reviewer.
    offset, calibration = parse(answer, oid, candidate, hand_rotvec_base_rad=public_hand_rotvec(hand_quat))
    from xr1_region_refinement import refine
    raw, refinement = refine(planner, raw, prompt, model_images,
                              BLIND_FIELDS, source, depths, camera_clip)
    if not isinstance(raw, dict) or set(raw) != set(BLIND_FIELDS):
        raise ValueError('relative_blind_schema_or_candidate_leak')
    if raw.get('reason_category') == 'candidate_on_target' or raw.get('frame') != 'wrist_camera':
        raise ValueError('relative_blind_candidate_comparison_or_frame')
    answer = copy.deepcopy(raw)
    answer['candidate_ref'] = cid
    offset, calibration = parse(answer, oid, candidate, hand_rotvec_base_rad=public_hand_rotvec(hand_quat))
    return answer, {'observation_ref': oid, 'candidate_ref': cid, 'offset_base_m': offset.tolist(),
                    'region_refinement': refinement,
                    'public_unmarked_wrist_tiles': tiles,
                    'calibration': calibration, 'raw_model_decision_without_candidate': raw,
                    'host_candidate_binding': 'after blind response; not model-echoed provenance',
                    'input_delivery': {'candidate_visible': False, 'feedback_visible': False,
                                       'candidate_overlays': [], 'public_candidate_edit_fields': None,
                                       'public_wrist_depth_preview': depth_metadata,
                                       'public_wide_depth_views': wide_depth, 'VLA_input_mutated': False,
                                       'prompt_characters': len(prompt)}}
