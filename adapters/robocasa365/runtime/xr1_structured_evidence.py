"""Generic source-linked model evidence schema; no task-specific instructions."""
import hashlib
import json
import numpy as np
from xr1_contract_ledger import validate_veto

FIELDS = ('veto_category', 'veto_evidence', 'expected_effect_scope')


def candidate_ref(candidate):
    return hashlib.sha256(np.ascontiguousarray(np.asarray(candidate, dtype=np.float32)).tobytes()).hexdigest()


def prompt(observation_ref, candidate, candidate_visible):
    references = {'observation_ref': observation_ref}
    if candidate_visible:
        references['candidate_ref'] = candidate_ref(candidate)
    return ('\nStructured evidence contract. Extend the requested JSON keys with veto_category, veto_evidence, expected_effect_scope, and expected_effect if not already requested. '
            'Contract references: '+json.dumps(references, separators=(',', ':'))+'\n'
            'For an actual guidance proposal, veto_category and veto_evidence must be null. '
            'For mode none or an empty waypoint list, veto_category must be target_not_visible, identity_contradiction or candidate_on_target. '
            'veto_evidence must be an object containing observation_ref exactly as supplied, view (left, right, wrist or multiple_current_views), '
            'observed_feature (a concrete description of what the current image shows), and target_relation (how that evidence bears on the requested target). '
            'Each description must contain at least four words and cannot merely state uncertainty. '
            'identity_contradiction additionally requires contradicting_feature describing the visible conflict. '
            + ('candidate_on_target additionally requires the supplied candidate_ref and comparison_kind visual_projection or metric_geometry, with a specific comparison to the target. ' if candidate_visible else
               'No candidate is supplied; candidate_on_target is unavailable in this control. Do not invent a candidate reference. ')
            + 'Unavailable depth, budget, tools or geometry are host evidence limitations, not proof that the target is invisible. '
            'expected_effect_scope must be ee_approach_only for a claim only about the robot approaching a waypoint, or object_or_task_effect for an object operation, grasp, contact or task-stage claim. '
            'expected_effect must be a nonempty observable hypothesis for the actual proposal or native fallback. '
            'Robot motion alone cannot support the latter claim. Do not infer completion or clearance from these fields.')


def validate(decision, observation_ref, candidate, candidate_visible, abstained):
    if not isinstance(decision.get('expected_effect'), str) or not decision['expected_effect'].strip():
        raise ValueError('missing_expected_effect')
    if decision.get('expected_effect_scope') not in {'ee_approach_only', 'object_or_task_effect'}:
        raise ValueError('missing_expected_effect_scope')
    if abstained:
        check = dict(decision, mode='none')
        valid, reason = validate_veto(check, observation_ref, candidate_ref(candidate), candidate_visible)
        if not valid:
            raise ValueError('invalid_veto_evidence:' + reason)
    elif decision.get('veto_category') is not None or decision.get('veto_evidence') is not None:
        raise ValueError('guidance_proposal_cannot_also_veto')
