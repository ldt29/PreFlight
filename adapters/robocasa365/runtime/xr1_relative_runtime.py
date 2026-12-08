"""One relative review/admission from allowlisted observations; no environment."""
import numpy as np
from xr1_relative_edit import target_action
from xr1_relative_phase import region_points
from xr1_relative_prompt import request


def review(planner, obs, step, candidate, candidate_seed, instruction, camera_clip,
           gate, *, closed=False, holding=False, phase=None, feedback=None,
           candidate_visible=True, feedback_visible=True):
    from core import CAMERAS, STATE_KEYS
    ee, hand, _, base, quat = [obs[k] for k in STATE_KEYS]
    before = gate.assess(ee, base, quat, candidate, closed=closed, holding=holding, phase=phase)
    record = {'step': step, 'condition_family': 'relative_candidate_edit',
              'candidate_seed': candidate_seed, 'model_call': False, 'approach_gate': before,
              'expected_fallback': 'Execute the existing VLA candidate; inspect the next public observation.',
              'requested_effect_scope': 'unexecuted until host/sampler admission',
              'object_effect_status': 'inconclusive', 'scope': 'Simulation only; no independent IK or scene-collision check'}
    if gate.stopped is not None:
        record.update(admission='approach_only_' + gate.stopped, decision_kind='control_off', recheck='irreversible first-approach handoff; native observations continue, no further model review')
        return None, record
    images = {side: obs[key] for side, key in CAMERAS.items()}
    facts = {'commanded_closed': bool(closed), 'grasp_confirmed_by_motion': bool(holding),
             'gripper_width_m': float(np.abs(obs[STATE_KEYS[2]]).sum()),
             'prior_phase_hypothesis': phase or 'unknown'}
    if gate.points_world is not None and feedback_visible:
        facts['range_proxy'] = {k: before.get(k) for k in ['observed_minimum_region_range_m', 'standoff_m', 'scope']}
    reviewer=request
    if not candidate_visible:
        from xr1_relative_controls import request as reviewer
    answer, data = reviewer(planner, images, step, ee, candidate, instruction, hand_quat=hand,
                           depths={side: obs.get(key+'_depth') for side,key in CAMERAS.items()}, camera_clip=camera_clip,
                           public_phase=facts, feedback=feedback if feedback_visible and candidate_visible else None)
    record.update(model_call=True, decision=answer, proposal_data=data,
                  requested_expected_effect=answer['expected_effect'], requested_effect_scope=answer['expected_effect_scope'], recheck=answer['recheck'])
    assessment = gate.assess(ee, base, quat, candidate, closed=closed, holding=holding,
                             phase=phase, decision=answer)
    record['approach_gate'] = assessment
    if answer['edit'] == 'no_edit':
        record.update(admission='relative_agent_veto' if answer['reason_category'] != 'phase_outside_scope' else 'relative_phase_scope_off',
                      decision_kind='agent_veto' if answer['reason_category'] != 'phase_outside_scope' else 'control_off')
        return None, record
    context = None
    region = answer['surface_region']
    if region is not None and answer['confidence'] >= .6:
        depths = {side: obs[key + '_depth'] for side, key in CAMERAS.items()}
        try:
            points, evidence = region_points(region, depths, camera_clip, ee, hand)
        except (ValueError, TypeError, KeyError) as exc:
            record.update(admission='relative_range_evidence_unavailable', decision_kind='host_reject', error=str(exc))
            return None, record
        context = {'entry': {'id': answer['target_role'], 'source': 'nominated_visible_region_range_only',
                             'region_points_base_m': points.tolist(), 'range_evidence': evidence,
                             'confidence': answer['confidence'], 'identity_scope': 'model hypothesis, not verified identity'}}
    assessment = gate.assess(ee, base, quat, candidate, closed=closed, holding=holding,
                             phase=phase, context=context, decision=answer)
    record['approach_gate'] = assessment
    if not assessment['allowed'] or context is None:
        record.update(admission='relative_host_' + assessment['reason'], decision_kind='host_reject')
        return None, record
    target, detail = target_action(candidate, ee, data['offset_base_m'])
    record['target_action_record'] = detail
    if not gate.selected_clear(target, ee, base, quat):
        record.update(admission='relative_target_action_enters_standoff', decision_kind='host_reject')
        return None, record
    context.update(kind='relative_candidate_edit', proposal=answer, observation_id=data['observation_ref'],
                   candidate_ref=data['candidate_ref'], candidate_seed=candidate_seed,
                   candidate=np.asarray(candidate, dtype=np.float32).tolist(), ee_base_m=np.asarray(ee).tolist(),
                   offset_base_m=data['offset_base_m'], calibration=data['calibration'],
                   strength=13., confidence=answer['confidence'], execution_horizon=16,
                   target_action_record=detail)
    record.update(admission='relative_edit_proposed', decision_kind='guide')
    return context, record
