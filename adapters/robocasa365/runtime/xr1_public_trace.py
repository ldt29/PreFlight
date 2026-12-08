"""Buffer public commands and state receipts for every arm, without selection.

Only allowlisted robot/camera observations are accepted. No simulator, reward,
success or evaluator interface is used. Disk output occurs after the rollout.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


STATE_KEYS = ('state.end_effector_position_relative', 'state.end_effector_rotation_relative',
              'state.gripper_qpos', 'state.base_position', 'state.base_rotation')
CAMERAS = {'left': 'video.robot0_agentview_left', 'right': 'video.robot0_agentview_right',
           'wrist': 'video.robot0_eye_in_hand'}


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def state(obs):
    result = {}
    for key in STATE_KEYS:
        value = np.asarray(obs[key])
        result[key] = {'value': value.tolist(), 'dtype': str(value.dtype), 'shape': list(value.shape),
                       'sha256': digest(value)}
    return result


def step_record(action, before_step, after_step, before, after):
    command = np.ascontiguousarray(action, dtype=np.float32)
    return {'before_step': before_step, 'after_step': after_step,
            'action': command.tolist(), 'action_sha256': digest(command),
            'action_space': 'float32 decoded normalized12 command before native convert_action',
            'consumed_by_step_counter': after_step > before_step,
            'before_public_state': before, 'after_public_state': state(after),
            'scope': 'Local step-call intent and observed public state/counter; not physical target achievement, object outcome or success.'}


def candidate_record(row, action, states, control_step, *, instruction=None, inference_options=None):
    # Copy into independent Python values; native input/action arrays are untouched.
    result = {key: row.get(key) for key in ('call', 'noise_seed', 'candidate_sha256', 'guided_request', 'state_sha256')}
    result.update(image_sha256=dict(row['image_sha256']), frame_indices=list(row.get('frame_indices') or []),
                  control_step=control_step, candidate=np.asarray(action, dtype=np.float32).tolist(),
                  public_state_history=np.asarray(states).tolist(), public_state_history_dtype=str(np.asarray(states).dtype),
                  scope='Native or guided sampler output before execution; unconsumed suffix is not executed.')
    result['instruction'] = instruction
    result['instruction_sha256'] = hashlib.sha256(instruction.encode('utf-8')).hexdigest() if isinstance(instruction, str) else None
    allowed = ('action_noise_seed', 'action_chunk_length', 'memory_episode_id', 'memory_control_step',
               'memory_reset', 'memory_history_frames', 'video_frame_indices')
    result['public_inference_options'] = {key: list(value) if isinstance(value, (list, tuple)) else value
        for key, value in (inference_options or {}).items() if key in allowed}
    return result


def write(output, steps, candidates, final_obs):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name, records in [('steps.jsonl', steps), ('candidates.jsonl', candidates)]:
        with (output / name).open('x') as f:
            for record in records:
                f.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')
    frames = {}
    for side, key in CAMERAS.items():
        pixels = np.asarray(final_obs[key])
        name = 'final_' + side + '.png'
        Image.fromarray(pixels).save(output / name)
        frames[side] = {'file': name, 'raw_sha256': digest(pixels)}
    with (output / 'final_observation.json').open('x') as f:
        json.dump({'state': state(final_obs), 'images': frames,
                   'scope': 'Last policy-visible observation, captured before evaluator scoring; no success or object-state assertion.'}, f, indent=2)
