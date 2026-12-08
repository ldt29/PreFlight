"""Opt-in Agent1 relative branch; existing quality/grasp checks run beforehand."""
import hashlib
import json
import time
import numpy as np
from scipy.spatial.transform import Rotation


def compact_feedback(items):
    result = []
    for item in items[-4:]:
        guide = item.get('guide') or {}
        later = item.get('next_observation') or {}
        row = {'step': item['step'], 'requested_offset_cm': guide.get('requested_offset_cm'),
               'requested_offset_frame': guide.get('requested_offset_frame', 'left_camera'),
               'requested_offset_base_m': guide.get('requested_offset_base_m'),
               'offset_frame_scope': 'The frame belongs to that past source observation, not the current moved wrist camera.',
               'sampled_nominal_endpoint_delta_base_m': guide.get('realized_nominal_endpoint_offset_base_m'),
               'scope': 'Nominal commands versus observed EE motion only; no object/contact/success or causal claim',
               'object_effect': 'inconclusive', 'observation_ref': later.get('source')}
        if later.get('consequence'):
            try:
                obs = json.loads(later['consequence'])
                before = np.asarray(obs['base_before']) + Rotation.from_quat(obs['base_quat_before']).apply(obs['ee_base_before'])
                after = np.asarray(obs['base_after']) + Rotation.from_quat(obs['base_quat_after']).apply(obs['ee_base_after'])
                row['observed_EE_displacement_world_m'] = (after-before).tolist()
                row['robot_geometry_status'] = 'observed_with_public_world_transform'
            except (ValueError, TypeError, KeyError):
                row['robot_geometry_status'] = 'inconclusive_invalid_public_transform'
        else:
            row['robot_geometry_status'] = 'pending_no_later_observation'
        result.append(row)
    if len(json.dumps(result, allow_nan=False)) > 8192:
        raise ValueError('relative_feedback_not_compact')
    return result


def decision(actor, obs, step, commanded_closed, candidate, candidate_seed):
    from core import STATE_KEYS
    from entry import observation_to_state
    from planner import PlannerInfrastructureFailure, BudgetExhausted, TokenBudgetExhausted
    from xr1_relative_runtime import review
    from xr1_review_budget import review_budget
    before = actor.approach_only.assess(obs[STATE_KEYS[0]], obs[STATE_KEYS[3]], obs[STATE_KEYS[4]], candidate,
                                        closed=bool(commanded_closed), holding=actor.grasp_confirmed, phase=actor.phase)
    allocation = review_budget(step, actor.episode_horizon, actor.planner.attempt_count, actor.planner.max_calls, priority=False)
    context = None
    record = {'step': step, 'model_call': False, 'decision': None, 'condition_family': 'relative_candidate_edit',
              'approach_gate': before, 'review_budget': allocation, 'current_phase': actor.phase,
              'grasp_confirmed': actor.grasp_confirmed, 'expected_fallback': 'Execute the existing native VLA candidate and inspect the next public observation.',
              'requested_effect_scope': 'unexecuted', 'object_effect_status': 'inconclusive',
              'recheck': 'Next public observation, subject to the unchanged call budget and irreversible approach handoff.'}
    if actor.approach_only.stopped is not None:
        record.update(admission='approach_only_' + actor.approach_only.stopped, decision_kind='control_off')
    elif not allocation['allowed']:
        record.update(admission=allocation['reason'], decision_kind='resource_fallback')
    else:
        try:
            context, actual = review(actor.planner, obs, step, candidate, candidate_seed,
                                     actor.instruction, actor.camera_clip, actor.approach_only,
                                     closed=bool(commanded_closed), holding=actor.grasp_confirmed, phase=actor.phase,
                                     feedback=compact_feedback(actor.feedback.guided_recent(4)) if actor.use_feedback else None,
                                     candidate_visible=getattr(actor,'candidate_visible',True),
                                     feedback_visible=actor.use_feedback)
            record.update(actual)
            answer = actual.get('decision') or {}
            if answer.get('phase'):
                actor.phase = answer['phase']
            if context is not None:
                state = np.ascontiguousarray(observation_to_state(obs), dtype=np.float32)
                context['public_state_ref'] = hashlib.sha256(state.tobytes()).hexdigest()
                context['public_state14'] = state.tolist()
                record['public_state_ref'] = context['public_state_ref']
        except (ValueError, TypeError, KeyError, IndexError, PlannerInfrastructureFailure, BudgetExhausted, TokenBudgetExhausted) as exc:
            record.update(admission='relative_model_or_schema_failure', decision_kind='host_reject', error=repr(exc), model_call=True)
    if record.get('model_call'):
        from xr1_rgbd_source_receipt import write as write_rgbd_source
        record['rgbd_sensor_source'] = write_rgbd_source(actor.directory, obs, candidate, step=step,
                                                        clip_m=actor.camera_clip, instruction=actor.instruction)
    actor.last_approach_gate = record['approach_gate']
    record.update(time_ns=time.time_ns(), guide_context=context, current_phase=actor.phase,
                  grasp_confirmed=actor.grasp_confirmed,
                  proprio={'ee_base': np.asarray(obs[STATE_KEYS[0]]).tolist(),
                           'ee_quat_base': np.asarray(obs[STATE_KEYS[1]]).tolist(),
                           'base_world': np.asarray(obs[STATE_KEYS[3]]).tolist(),
                           'base_quat': np.asarray(obs[STATE_KEYS[4]]).tolist(),
                           'gripper_width': float(np.abs(obs[STATE_KEYS[2]]).sum()), 'command_closed': bool(commanded_closed)})
    record.update(actor._decision_age_telemetry())
    with (actor.directory / 'decisions.jsonl').open('a') as handle:
        handle.write(json.dumps(record, allow_nan=False) + '\n')
    actor.last_decision = {k: v for k, v in record.items() if k != 'guide_context'}
    actor.chunks += 1
    return context
