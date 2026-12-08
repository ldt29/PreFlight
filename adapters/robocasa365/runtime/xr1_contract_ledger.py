"""Public-evidence-only canonical records, separate from model-visible history.

This ledger observes native selections and consumed prefixes. It never selects
an action, grants a safety pass, or infers object success from robot motion.
"""
from copy import deepcopy
import hashlib
import json
import time

import numpy as np


VETO_CATEGORIES = {'candidate_on_target', 'target_not_visible', 'identity_contradiction'}


def validate_veto(decision, observation_ref, candidate_ref, candidate_visible=True):
    """Validate source-linked claim structure, not truth of a visual assertion."""
    if not isinstance(decision, dict) or decision.get('mode') != 'none':
        return False, 'not_a_model_veto'
    category = decision.get('veto_category')
    evidence = decision.get('veto_evidence')
    if category not in VETO_CATEGORIES or not isinstance(evidence, dict):
        return False, 'missing_structured_veto_evidence'
    if evidence.get('observation_ref') != observation_ref:
        return False, 'veto_observation_reference_mismatch'
    if evidence.get('view') not in {'left', 'right', 'wrist', 'multiple_current_views'}:
        return False, 'missing_current_view_reference'
    # Separate the observed scene description from the inferred relation.
    for key in ('observed_feature', 'target_relation'):
        value = evidence.get(key)
        if not isinstance(value, str) or len(value.strip().split()) < 4:
            return False, 'missing_concrete_veto_description'
    if category == 'candidate_on_target':
        if not candidate_visible or evidence.get('candidate_ref') != candidate_ref:
            return False, 'veto_candidate_reference_mismatch'
        if evidence.get('comparison_kind') not in {'visual_projection', 'metric_geometry'}:
            return False, 'missing_candidate_target_comparison'
    if category == 'identity_contradiction':
        if not isinstance(evidence.get('contradicting_feature'), str) or not evidence['contradicting_feature'].strip():
            return False, 'missing_identity_contradiction'
    return True, 'source_linked_model_claim_requires_visual_audit'


def decision_kind(native, guide, observation_ref, candidate_ref, candidate_visible):
    reason = native.get('admission', 'unavailable')
    raw = native.get('decision') or {}
    if guide.get('active'):
        return 'guide', None
    if reason in {'review_budget_deferred', 'hard_call_budget_exhausted'}:
        return 'resource_fallback', reason
    if native.get('error'):
        return 'host_reject', 'model_or_host_error'
    waypoint = native.get('waypoint_review') or {}
    if waypoint.get('status') == 'model_abstained' and waypoint.get('veto_structure_valid') is True:
        return 'agent_veto', 'source_linked_waypoint_model_claim_requires_visual_audit'
    if raw.get('mode') == 'none':
        valid, detail = validate_veto(raw, observation_ref, candidate_ref, candidate_visible)
        return ('agent_veto', detail) if valid else ('host_reject', detail)
    if reason == 'reuse_without_fresh_target':
        return 'reuse', reason
    return 'host_reject', guide.get('reason') or reason


def geometry_outcome(summary, goal):
    """Conservative measured base-frame proximity claim, never object outcome."""
    try:
        start = np.asarray(summary['ee_base_before'], dtype=float)
        end = np.asarray(summary['ee_base_after'], dtype=float)
        target = np.asarray(goal, dtype=float)
        if any(x.shape != (3,) or not np.isfinite(x).all() for x in (start, end, target)):
            raise ValueError('invalid geometry')
        # Do not interpret points in changed frames without an attested mapping.
        if not np.array_equal(summary['base_before'], summary['base_after']) or not np.array_equal(summary['base_quat_before'], summary['base_quat_after']):
            return {'relation': 'inconclusive', 'reason': 'base_frame_changed_no_world_target_mapping'}
        progress = float(np.linalg.norm(start-target) - np.linalg.norm(end-target))
        label = 'supported' if progress > 1e-6 else 'contradicted' if progress < -1e-6 else 'inconclusive'
        return {'relation': label, 'distance_reduction_m': progress,
                'reason': 'public_ee_proximity_only_not_contact_or_object_effect'}
    except (KeyError, ValueError, TypeError):
        return {'relation': 'inconclusive', 'reason': 'missing_or_invalid_public_geometry'}


class ContractLedger:
    def __init__(self, path):
        self.path = path
        self.pending = None
        self.counts = {}
        self.latest_updates = []

    def trust_view(self, limit=4):
        if type(limit) is not int or not 1 <= limit <= 4:
            raise ValueError('invalid trust summary limit')
        return deepcopy(self.latest_updates[-limit:])

    def append(self, record):
        with self.path.open('a') as f:
            f.write(json.dumps(record, allow_nan=False, separators=(',', ':')) + '\n')

    def begin(self, *, step, native, guide, candidate, selected, issued_steps,
              observation_ref, candidate_visible, target_evidence=None, version='xr1_contract_ledger_v1'):
        if self.pending is not None:
            raise ValueError('unresolved canonical prefix')
        c, s = np.asarray(candidate, dtype=np.float32), np.asarray(selected, dtype=np.float32)
        if c.shape != (16, 12) or s.shape != c.shape or not np.isfinite(c).all() or not np.isfinite(s).all():
            raise ValueError('invalid canonical action block')
        if type(issued_steps) is not int or not 1 <= issued_steps <= 16:
            raise ValueError('invalid issued prefix')
        candidate_ref = hashlib.sha256(np.ascontiguousarray(c).tobytes()).hexdigest()
        selected_ref = hashlib.sha256(np.ascontiguousarray(s).tobytes()).hexdigest()
        raw = native.get('decision') or {}
        waypoint_review = native.get('waypoint_review') or {}
        kind, fallback = decision_kind(native, guide, observation_ref, candidate_ref, candidate_visible)
        phase = raw.get('phase', 'unknown')
        if phase not in {'observe', 'approach', 'contact', 'grasp', 'transport', 'place', 'recover', 'interact'}:
            phase = 'unknown'
        model_effect = raw.get('expected_effect')
        applied_scope = waypoint_review.get('expected_effect_scope', raw.get('expected_effect_scope', 'object_or_task_effect'))
        applied_effect = waypoint_review.get('expected_effect', model_effect)
        effect = applied_effect if guide.get('active') and isinstance(applied_effect, str) and applied_effect.strip() else 'Execute the selected native fallback and observe the resulting public robot/camera state.'
        model_supplied = bool(guide.get('active') and isinstance(applied_effect, str) and applied_effect.strip())
        derivation = 'model_waypoint_or_localization' if model_supplied else 'host_native_fallback'
        if guide.get('active') and not model_supplied:
            effect = 'No model-supplied effect is available; observe the consumed prefix without claiming support.'
            derivation = 'unavailable_active_claim'
        if guide.get('active') and applied_scope == 'ee_approach_only':
            effect = 'EE base-relative distance to the final commanded waypoint will decrease over the issued prefix; no claim about object manipulation, contact, grasp or task completion.'
            model_supplied = False
            derivation = 'canonical_translation_of_model_scope'
        recheck = {'trigger': 'next_consumed_prefix_observation', 'expected_step': step + issued_steps,
                   'model_completion_criterion': raw.get('completion_criterion'),
                   'further_model_review_available': False if fallback == 'hard_call_budget_exhausted' else None}
        actual_mode = guide.get('mode') if guide.get('active') else 'none'
        family = {'G1': 'cost_guidance', 'G2': 'inpainting', 'none': 'none'}.get(actual_mode, 'unknown')
        target_key = tuple(raw.get(k) if isinstance(raw.get(k), str) else None
                           for k in ('target_id', 'label', 'part')) + (family,)
        record = {'version': version, 'decision_id': 'chunk@' + str(step), 'chunk_id': step,
                  'event': 'selected_and_issued_prefix', 'observation_ref': observation_ref,
                  'selection_time_ns': time.time_ns(), 'clock_scope': 'host selection receipt; not sensor capture',
                  'native_decision_record_ref': 'decisions.jsonl#step=' + str(step),
                  'candidate_ref': candidate_ref, 'selected_ref': selected_ref,
                  'candidate_hash_encoding': 'float32 contiguous normalized16x12 bytes',
                  'phase': phase, 'phase_evidence': raw.get('rationale'),
                  'target': {'id': raw.get('target_id'), 'label': raw.get('label'), 'part': raw.get('part'),
                             'source': guide.get('source'), 'frame': guide.get('frame'),
                             'measurement_evidence': deepcopy(target_evidence),
                             'confidence_kind': 'native uncalibrated model/geometry proxy, not probability',
                             'waypoints_m': guide.get('waypoints_m'), 'arm': 'configured_XR1_manipulator'},
                  'requested_mode': raw.get('mode'), 'applied_mode': actual_mode,
                  'mode_family': family,
                  'requested_strength': raw.get('strength'), 'applied_strength': guide.get('selected_strength', 0.),
                  'decision_kind': kind, 'agent_veto': kind == 'agent_veto',
                  'veto_category': waypoint_review.get('veto_category', raw.get('veto_category')),
                  'veto_evidence': waypoint_review.get('veto_evidence', raw.get('veto_evidence')),
                  'evidence_validity': 'model_claim_not_independently_visually_verified',
                  'fallback_reason': fallback, 'native_admission': native.get('admission'),
                  'expected_effect': effect, 'requested_expected_effect': model_effect,
                  'waypoint_model_expected_effect': waypoint_review.get('expected_effect'),
                  'applied_expected_effect_scope': applied_scope if guide.get('active') else None,
                  'expected_effect_is_model_supplied': model_supplied,
                  'expected_effect_derivation': derivation, 'recheck': recheck,
                  'selected_rows': 16, 'issued_prefix_steps': issued_steps,
                  'issued_prefix': s[:issued_steps].tolist(),
                  'issued_prefix_scope': 'prefix requested of the local sequential executor; actual backend calls and consumption recorded in the later event',
                  'consumed_prefix_steps': None, 'observed_outcome': 'pending',
                  'native_selected_record_ref': 'blocks.jsonl#step=' + str(step),
                  'actual_action_log_ref': 'actions.jsonl#steps=' + str(step) + ':' + str(step + issued_steps),
                  'independent_ik': 'not_checked_sim_only', 'scene_collision': 'not_checked_sim_only'}
        applied_claim = deepcopy(raw)
        applied_claim['expected_effect_scope'] = applied_scope
        self.pending = (deepcopy(record), target_key, deepcopy(guide), applied_claim)
        self.append(record)

    def observe(self, *, step, observation_ref=None, summary=None, backend_step_calls=None):
        if self.pending is None:
            raise ValueError('no canonical selection')
        selected, key, guide, raw = self.pending
        consumed = step - selected['chunk_id']
        if type(consumed) is not int or not 0 <= consumed <= selected['issued_prefix_steps']:
            raise ValueError('invalid consumed prefix')
        if backend_step_calls is not None and (type(backend_step_calls) is not int or not consumed <= backend_step_calls <= selected['issued_prefix_steps']):
            raise ValueError('invalid backend dispatch count')
        observed = consumed > 0 and observation_ref is not None and isinstance(summary, dict)
        claim = raw.get('expected_effect_scope', 'object_or_task_effect')
        geometric = geometry_outcome(summary, (guide.get('waypoints_m') or [None])[-1]) if observed and guide.get('active') else {'relation': 'inconclusive', 'reason': 'no_observed_guidance_prefix'}
        relation = geometric['relation'] if observed and consumed == selected['issued_prefix_steps'] and guide.get('active') and claim == 'ee_approach_only' else 'inconclusive' if observed else 'pending'
        before = deepcopy(self.counts.get(key, {'supported': 0, 'contradicted': 0, 'inconclusive': 0}))
        after = deepcopy(before)
        if observed and guide.get('active'):
            after[relation] += 1
            self.counts[key] = deepcopy(after)
        update = {'event': 'observed_consumed_prefix', 'decision_id': selected['decision_id'],
                  'chunk_id': selected['chunk_id'], 'consumed_prefix_steps': consumed,
                  'consumed_prefix': selected['issued_prefix'][:consumed],
                  'backend_step_calls_attempted': backend_step_calls,
                  'backend_issued_prefix': selected['issued_prefix'][:backend_step_calls] if backend_step_calls is not None else None,
                  'dispatch_scope': 'local backend.step calls attempted; environment consumption and observed motion are separate evidence',
                  'later_observation_ref': observation_ref, 'observed_outcome': relation,
                  'expected_effect_scope': claim, 'geometry_auxiliary_claim': geometric,
                  'issued_prefix_completed': consumed == selected['issued_prefix_steps'],
                  'object_contact_grasp_completion': 'unknown',
                  'trust_update': {'key': list(key), 'before': before, 'after': after,
                                   'evidence_ref': observation_ref,
                                   'updated': observed and bool(guide.get('active')),
                                   'meaning': 'empirical evidence counts, not calibrated probability or policy-off gate'}}
        self.append(update)
        if observed and guide.get('active'):
            self.latest_updates.append({'target_strategy_hypothesis':list(key), 'counts':deepcopy(after),
                'expected_effect_scope':claim, 'latest_outcome':relation,
                'evidence_ref':observation_ref, 'geometry_auxiliary_claim':deepcopy(geometric),
                'object_contact_grasp_completion':'unknown'})
            self.latest_updates = self.latest_updates[-4:]
        self.pending = None
        return update
