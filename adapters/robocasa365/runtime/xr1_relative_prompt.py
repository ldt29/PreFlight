"""Relative-edit reviewer input: copied RGB overlays, never modified VLA input."""
import json
import math
import numpy as np
from PIL import Image, ImageDraw
from scipy.spatial.transform import Rotation
from xr1_relative_edit import AXES, BINS_CM, FIELDS, camera_basis, candidate_hash, nominal_path, parse


def previews(images, candidate, ee):
    from xr1_candidate_overlay import project_base
    path = nominal_path(candidate, ee)
    outputs = []
    coordinates = {}
    for side in ('left', 'right'):
        frame = np.asarray(images[side])
        if frame.shape != (256, 256, 3) or frame.dtype != np.uint8:
            raise ValueError('relative_image_shape_or_dtype')
        image = Image.fromarray(frame.copy())
        draw = ImageDraw.Draw(image)
        previous = project_base(ee, side)
        points = []
        for index, point in enumerate(path):
            uv = project_base(point, side)
            if uv is not None:
                if previous is not None:
                    draw.line((*previous, *uv), fill=(255, 40, 40), width=2)
                if index in (3, 7, 11, 15):
                    x, y = uv
                    draw.ellipse((x-3, y-3, x+3, y+3), fill=(255, 40, 40), outline='white')
                    draw.text((x+4, y-4), str(index+1), fill='white')
                    points.append({'candidate_step': index+1, 'pixel_256': uv})
            previous = uv
        start = project_base(ee, side)
        if start is not None:
            x, y = start
            draw.line((x-4, y, x+4, y), fill='cyan', width=1)
            draw.line((x, y-4, x, y+4), fill='cyan', width=1)
        outputs.append((side + '_candidate_path', np.asarray(image)))
        coordinates[side] = points
    return outputs, coordinates


def request(planner, images, step, ee, candidate, instruction, *, hand_quat, depths, camera_clip, public_phase=None, feedback=None):
    from core import STEREO, CAMERAS
    from xr1_waypoint_runtime import observation_id
    source = {side: np.asarray(images[side]) for side in ('left', 'right', 'wrist')}
    for image in source.values():
        if image.shape != (256, 256, 3) or image.dtype != np.uint8:
            raise ValueError('relative_current_view_contract')
    oid = observation_id({CAMERAS[k]: v for k, v in source.items()}, step)
    cid = candidate_hash(candidate)
    extra, pixels = previews(source, candidate, ee)
    from xr1_wrist_candidate_overlay import overlay as wrist_overlay
    wrist_image, pixels['wrist'], wrist_calibration = wrist_overlay(source['wrist'], candidate, ee, hand_quat)
    extra.append(('wrist_candidate_path', wrist_image))
    from xr1_wrist_depth_preview import preview as depth_preview
    depth_image, depth_metadata = depth_preview(depths['wrist'], camera_clip, candidate, ee, hand_quat)
    extra.append(('wrist_metric_depth', depth_image))
    from xr1_public_edit_fields import previews as edit_field_previews
    geometry_images, geometry_metadata = edit_field_previews(source['wrist'], depths['wrist'], camera_clip, candidate, ee, hand_quat)
    extra.extend(geometry_images)
    from xr1_relative_frame import public_hand_rotvec, wrist_basis
    hand_rotvec = public_hand_rotvec(hand_quat)
    basis, calibration = wrist_basis(hand_rotvec)
    camera_endpoint = Rotation.from_quat([.707107, .707107, 0., 0.]).inv().apply(
        Rotation.from_quat(hand_quat).inv().apply(nominal_path(candidate, ee)[-1] - np.asarray(ee)) - [.05, 0., -.097])
    distance = -float(camera_endpoint[2])
    scale = .01 * 256 / (2 * math.tan(math.radians(75)/2)) / distance if distance > .02 else None
    prompt = (
        'Supervise a frozen robot VLA using only the supplied current RGB views, public robot facts and its unexecuted candidate path. '
        'Task: ' + instruction + '\n'
        'Propose a RELATIVE CANDIDATE EDIT by default during the first observable noncontact approach. '
        'Do not localize or output an absolute 3D point or numeric joint commands. Choose signed centimeter bins per axis: ' + json.dumps(BINS_CM) + '. '
        'The frame is wrist_camera: right is toward the RIGHT of the unmodified CURRENT WRIST camera image; up is toward its TOP; forward is AWAY from that wrist camera into the scene. '
        'Negative values reverse the corresponding direction. This camera frame is fixed at the CURRENT public hand pose for this chunk; the host rotates this displacement into the action frame without adding a camera origin. The left and right wide-camera image axes differ. '
        'The cyan cross is the current EE projection. Red connected dots are the candidate NOMINAL EE path, labeled4,8,12,16. '
        'They can be behind occluders and are approximate commands, not observed future motion, target identity, contact or clearance. '
        'The additional wrist_candidate_path image projects the same nominal candidate in the CURRENT observed wrist-camera pose, held fixed for this preview; it does not predict future moving-camera images. '
        'Its red dots and cyan cross use the same labels. The unmarked wrist image remains the identity evidence; output axes now belong to this current wrist image, not the left or right wide image. '
        'Inspect unmarked images for identity. Output the offset of the candidate16-step endpoint that would improve the visible approach; '
        'the host smoothly ramps this offset from zero at the first action and keeps orientation, gripper and base actions native. '
        'Host action bounds can reduce the realized edit; a requested edit is not achieved motion. '
        'Use camera comparisons to infer direction. Do not turn a2D pixel difference directly into an invented depth direction. '
        'The additional wrist_metric_depth image is the CURRENT public wrist depth sensor, in meters with the displayed logarithmic color legend. Black pixels are invalid or outside0.05..3m. '
        'Its white circle16 marks the same nominal candidate endpoint projection; its NOMINAL depth from the current wrist camera is ' + json.dumps(depth_metadata['candidate16_nominal_camera_depth_m']) + 'm. '
        'Compare the observed depth color of the visible intended surface with this nominal candidate depth when choosing wrist-forward/backward bins. This is camera depth, not Euclidean EE distance. '
        'A depth pixel measures the first visible surface and may be robot/background or an occluder; it does not show hidden surfaces or prove target identity, contact or clearance. '
        'Three additional public geometry fields show wrist-right/up/forward stand-off corrections in coarse cm bins. '
        'For EVERY visible depth pixel the tool computes its EE-side0.15m stand-off point, subtracts the native candidate16 endpoint, then rotates that displacement into CURRENT wrist axes. '
        'First identify the intended functional part in the unmarked RGB images, then inspect its matching pixel location in EACH field. Do not read the candidate-circle pixel as if it were the target part. '
        'Negative corrections are blue, positive corrections red, zero near white. If any axis exceeds5cm, the WHOLE3D vector is uniformly rescaled before coarse-bin display, preserving its direction rather than clipping axes independently. '
        'The displayed bins describe this bounded directional prior, not the full surface-to-stand-off gap. Gray means unavailable depth or that surface is already within0.15m of the current EE. '
        'These are mathematical priors for all visible surfaces, with NO target labels. They do not certify which part is correct, hidden geometry, contact, traversability, IK or scene collision. '
        'Choose the coarse relative edit using the intended part and observable evidence; host/sampler bounds can reduce its realization. '
        'Each1cm wrist-camera-right/up offset has approximately ' + json.dumps(scale) + ' wrist pixels at the candidate endpoint depth, a public calibration proxy rather than target depth. '
        'XR1 guidance ends at a0.15m EE-to-observed-target-region stand-off, BEFORE contact. Contact, operation, grasp, transport and place run the VLA. '
        'For the phase RANGE CHECK ONLY, nominate one compact current visible surface region with surface_region={camera:left/right/wrist,box_xyxy:[x0,y0,x1,y1]} in the supplied256x256 unmarked view. '
        'Use an inclusive box with each extent4..96pixels, enclosing the relevant physical surface and avoiding robot/background. '
        'No stereo correspondence or absolute 3D point is requested. Host RGBD checks only a conservative range proxy for this region; it does not certify its identity, reachability or collision clearance. '
        'Use null if no such region is visible. An unavailable region blocks host guidance without inventing target geometry. '
        'Never infer holding from a closed command, nor contact or task completion from a path/waypoint. Never veto solely for age or bare uncertainty. '
        'A no_edit requires zero bins and current observable evidence for candidate_on_target, target_not_visible or identity_contradiction; '
        'phase_outside_scope is a host-scope hypothesis with observable phase evidence, not one of those model vetoes. '
        'For an edit or phase_outside_scope, veto_category and veto_evidence must be null. '
        'For an actual no_edit veto, veto_category must equal reason_category. veto_evidence must contain observation_ref echoed exactly, '
        'view (left/right/wrist/multiple_current_views), observed_feature and target_relation. Both descriptions need at least four words of concrete visible evidence, not generic uncertainty. '
        'identity_contradiction also requires contradicting_feature. candidate_on_target also requires the exact candidate_ref, comparison_kind visual_projection or metric_geometry, and a specific candidate/target comparison. '
        'expected_effect_scope is ee_approach_only or object_or_task_effect; EE motion alone supports only the former. '
        'State concrete features and comparisons in reason_evidence, referring to these current views and the displayed candidate. '
        'identity_status is consistent/uncertain/contradicted; confidence is an uncalibrated0..1 score, never a probability guarantee. '
        'phase is approach/contact/grasp/transport/place/observe/unknown. target_role is interaction_target/grasp_object/place_target. '
        'An edit requires approach phase and no visible identity contradiction. part names the visible physical part. '
        'expected_effect and recheck must be observable hypotheses and a next-observation trigger, never evaluator success. '
        'Return only JSON with exactly these keys: ' + ','.join(FIELDS) + '. '
        'edit is edit or no_edit, frame is wrist_camera, offset_cm has exactly right,up,forward integer bins. '
        'reason_category is current_visible_misalignment/candidate_on_target/target_not_visible/identity_contradiction/phase_outside_scope. '
        'Echo observation_ref=' + oid + ' and candidate_ref=' + cid + '.\n'
        'Public phase/gripper facts: ' + json.dumps(public_phase or {}, allow_nan=False) + '\n'
        'Nominal candidate projections: ' + json.dumps(pixels, allow_nan=False)
    )
    if feedback is not None:
        if not isinstance(feedback, list) or len(feedback) > 4:
            raise ValueError('relative_feedback_not_compact')
        prompt += '\nRecent compact public intervention records: ' + json.dumps(feedback, allow_nan=False) + '. Command deltas and observed EE motion do not establish object effects, contact, causality or completion.'
    from xr1_part_association_rule import RULE
    prompt += RULE
    from xr1_candidate_horizon_rule import RULE as HORIZON_RULE
    prompt += HORIZON_RULE
    from xr1_wrist_tiles import augment
    prompt, model_images, tiles = augment(prompt, list(source.items()) + extra, source['wrist'])
    from xr1_rgbd_sensor_interface import augment as augment_rgbd
    prompt, model_images, wide_depth = augment_rgbd(prompt, model_images, depths, camera_clip)
    answer = planner.call(prompt, model_images, FIELDS)
    if answer.get('frame') != 'wrist_camera':
        raise ValueError('relative_wrist_requested_frame_mismatch')
    offset, transform = parse(answer, oid, candidate, hand_rotvec_base_rad=hand_rotvec)
    from xr1_region_refinement import refine
    answer, refinement = refine(planner, answer, prompt, model_images, FIELDS,
                                 source, depths, camera_clip, candidate=candidate, ee=ee, hand_quat=hand_quat)
    if answer.get('frame') != 'wrist_camera':
        raise ValueError('relative_wrist_requested_frame_mismatch')
    offset, transform = parse(answer, oid, candidate, hand_rotvec_base_rad=hand_rotvec)
    return answer, {'observation_ref': oid, 'candidate_ref': cid, 'offset_base_m': offset.tolist(),
                    'region_refinement': refinement,
                    'public_unmarked_wrist_tiles': tiles,
                    'calibration': transform, 'projected_candidate': pixels,
                    'input_delivery': {'raw_view_dimensions': [256, 256], 'candidate_overlays': ['left_candidate_path', 'right_candidate_path', 'wrist_candidate_path'],
                                       'public_wrist_depth_preview': depth_metadata,
                                       'public_wide_depth_views': wide_depth,
                                       'public_candidate_edit_fields': geometry_metadata,
                                       'wrist_preview_calibration': wrist_calibration,
                                       'VLA_input_mutated': False, 'prompt_characters': len(prompt)}}
