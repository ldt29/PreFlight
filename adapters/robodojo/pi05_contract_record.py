"""Prepared native-to-shared record mapping; no action or admission decisions.

Not imported by the actor until explicitly integrated in a later version.
Model object/task hypotheses and a measured robot-geometry claim stay separate.
"""
import copy
import math
import numpy as np

PHASES = {'approach', 'grasp', 'transport', 'place', 'interact', 'observe', 'recover', 'unknown', 'done', 'withdrawal'}
VETOES = {'candidate_on_target', 'target_not_visible', 'identity_contradiction'}
SOURCES = {'current_head', 'current_wrist', 'observation_history', 'candidate_preview'}
GUIDED = {'accepted', 'agp_service_execution_accepted'}


def _point(value):
    p = np.asarray(value, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError('finite metric three-vector required')
    return p


def validated_veto(decision, *, candidate_visible, available_sources=None):
    """Validate explicit source linkage; semantic truth still needs visual audit."""
    if not isinstance(decision, dict) or decision.get('intervene') is not False:
        return None
    if decision.get('arm') != 'none' or decision.get('strength') != 0:
        return None
    category = decision.get('veto_category')
    evidence = decision.get('veto_evidence')
    if category not in VETOES or not isinstance(evidence, dict):
        return None
    source, text = evidence.get('source'), evidence.get('evidence')
    allowed = {'current_head'} | ({'candidate_preview'} if candidate_visible else set()) if available_sources is None else set(available_sources)
    if source not in SOURCES or source not in allowed or not isinstance(text, str) or not text.strip():
        return None
    bare=' '.join(''.join(c.lower() if c.isalnum() else ' ' for c in text).split())
    if bare in {'unknown','uncertain','i am uncertain','not sure','i am not sure','looks fine','it looks fine','candidate looks fine','candidate is fine','insufficient evidence','not enough evidence','cannot tell'}:
        return None
    if category == 'target_not_visible' and decision.get('target_visible') is not False:
        return None
    if category == 'candidate_on_target' and (decision.get('target_visible') is not True or decision.get('target_point_on_target') is not True):
        return None
    if source == 'candidate_preview' and not candidate_visible:
        return None
    if category == 'candidate_on_target' and (not candidate_visible or source != 'candidate_preview'):
        return None
    return {'category': category, 'source': source, 'evidence': text,
            'validation_scope': 'structured category/source linkage only; observable truth requires audit'}


def suggestion(report, *, version, episode_id, observation_ref, candidate_ref,
               action_ref, decision_time=None, candidate_visible=True):
    """Lossless links plus conservative shared meanings, including native off paths."""
    chunk = report['chunk']
    if type(chunk) is not int or chunk < 0 or not version or not episode_id:
        raise ValueError('version, episode and chunk linkage required')
    decision = (report.get('decision') or {}).get('output') or {}
    if not isinstance(decision, dict):
        decision = {}
    admission = report.get('admission')
    if not isinstance(admission, str) or not admission:
        raise ValueError('native admission required')
    veto = validated_veto(decision, candidate_visible=candidate_visible,available_sources=report.get('available_veto_sources'))
    semantic_scope=None
    if report.get('design_version')=='1.5':
        semantic=(report.get('v15_semantics') or {}).get('validated') or {}
        from pi05_v15_scope import canonical
        if semantic:semantic_scope=canonical(semantic)
        from pi05_v15_marks import CATEGORIES
        if semantic_scope and semantic_scope['kind']=='agent_veto' and semantic.get('veto') is True and semantic.get('selected_mark_id') is None and semantic.get('reason_category') in CATEGORIES and isinstance(semantic.get('reason_evidence'),str) and semantic['reason_evidence'].strip() and semantic.get('proposal_set_ref')==(report.get('v15_proposal') or {}).get('proposal_set_ref'):
            veto={'category':semantic['reason_category'],'source':'current_multiview_marks','evidence':semantic['reason_evidence'],'validation_scope':'Mark-set/category/observable-text linkage only; semantic truth requires offline/live image audit.'}
    if admission in GUIDED:
        kind = 'guide'
    elif admission == 'baseline':
        kind = 'control_off'
    elif admission in {'agent_abstain','agent_veto'} and veto:
        kind = 'agent_veto'
    elif admission=='candidates_equivalent':
        kind='comparison_equivalent'
    elif ((report.get('shadow') or {}).get('execution_gate') or {}).get('reason')=='verifier_fallback':
        kind='verifier_fallback'
    elif admission in {'review_error', 'call_budget_exhausted','v14_verification_budget_unavailable'} or report.get('wrapped_review_failures'):
        kind = 'resource_fallback'
    else:
        kind = 'host_reject'
    guided = kind == 'guide'
    shadow = report.get('shadow') or {}
    applied = shadow.get('guidance_strength') if guided else 0.
    if guided and applied is None:
        accepted = [x for x in report.get('backtrack_attempts', []) if x.get('accepted')]
        applied = accepted[-1].get('strength') if accepted else None
    action = copy.deepcopy(report.get('agent_tcp_action'))
    geometry_effect = None
    if guided and action:
        geometry_effect = 'Observe whether the selected-arm TCP gets closer to the proposed world-frame TCP goal at the next public observation; this does not establish object motion, contact, grasp, safety, causal benefit or task success.'
    fallback_effect = 'Continue the already-generated frozen VLA candidate and reobserve; object outcome is unknown.'
    phase = decision.get('phase', 'unknown')
    point_condition = copy.deepcopy(report.get('point_condition'))
    oracle = report.get('target_source') == 'PRIVILEGED_ORACLE_DIAGNOSTIC_ONLY'
    return {
        'schema_version': 'memguide_dojo_native_mapping_v1_5' if report.get('design_version')=='1.5' else 'memguide_dojo_native_mapping_v1_4' if 'native_sampler_mode' in report else 'memguide_dojo_native_mapping_v1', 'version': version,
        'design_version':report.get('design_version'),
        'semantic_mark_selection':copy.deepcopy(report.get('v15_semantics')),
        'canonical_semantic_scope':copy.deepcopy(semantic_scope),
        'geometry_prior_context_ref':copy.deepcopy(report.get('v15_geometry_prior')),
        'current_proposal_set':copy.deepcopy(report.get('v15_proposal')),
        'selected_mask_support':copy.deepcopy(report.get('v15_selected_mark')),
        'deterministic_geometry':copy.deepcopy(report.get('v15_geometry')),
        'native_actuator_binding':copy.deepcopy(report.get('v15_actuator_binding')),
        'episode_id': episode_id, 'chunk_id': chunk, 'decision_id': f'{episode_id}:{chunk}',
        'observation_ref': copy.deepcopy(observation_ref),
        'candidate_ref': copy.deepcopy(candidate_ref), 'decision_time': decision_time,
        'native_report_ref': {'event': 'chunk', 'chunk': chunk},
        'phase': phase if phase in PHASES else 'unknown', 'native_phase': phase,
        'phase_evidence': decision.get('reason'),
        'target_mode_requested':report.get('target_mode_requested'),
        'target_mode_applied':report.get('target_mode_applied'),
        'comparison':copy.deepcopy(report.get('comparison')),
        'verification':copy.deepcopy(report.get('verification')),
        'stage_hysteresis':copy.deepcopy(report.get('stage_hysteresis')),
        'native_sampler_mode':report.get('native_sampler_mode'),
        'target_mode': 'comparison' if report.get('target_mode_applied')=='comparison' else 'absolute' if point_condition else 'relative' if action else 'no_edit',
        'target': {'role_hypothesis': report.get('target_role'), 'arm': decision.get('arm'),
                   'part_hypothesis': report.get('target_part_hypothesis'),
                   'confidence_kind':'uncalibrated discrete visual-support and public-geometry gates',
                   'visual_support':{'target_visible':decision.get('target_visible'),'target_point_on_target':decision.get('target_point_on_target')},
                   'condition_kind': 'absolute_keypoint_bounded_approach' if point_condition else 'current_tcp_relative_goal' if action else None,
                   'point_condition': point_condition, 'units': 'm' if action else None,
                   'condition_frame': {'delta':'selected_arm_base','goal':'public_world','calibration_ref':copy.deepcopy(observation_ref)} if action else None,
                   'proposed_tcp_action': action, 'point_hypothesis': copy.deepcopy(report.get('ground')),
                   'identity_scope': 'PRIVILEGED oracle diagnostic only, never agent performance' if oracle else 'model/tool hypothesis with separately logged native checks; not identity truth'},
        'target_source': 'PRIVILEGED_ORACLE_DIAGNOSTIC_ONLY' if oracle else 'checked_native_RGBD_keypoint' if point_condition else 'current_tcp_plus_model_relative_offset' if action else 'unavailable',
        'native_object_point_source': report.get('target_source'),
        'mode': {'requested_native': decision.get('intervene'), 'applied_native': admission,
                 'semantic_family': 'cost_guidance' if guided else 'none'},
        'strength': {'requested_native_review_scale': decision.get('strength'),
                     'review_scale': [0, 1, 5], 'applied_sampler_cost_coefficient': applied,
                     'backtracking': copy.deepcopy(shadow.get('strength_attempts', report.get('backtrack_attempts'))),
                     'scope': 'review strength and native AGP sampler coefficient are distinct scales'},
        'decision_kind': kind, 'veto': kind == 'agent_veto',
        'reason_category': (veto['category'] if kind == 'agent_veto' else
                            'unvalidated_agent_abstention' if admission == 'agent_abstain' else admission),
        'reason_evidence': veto if kind == 'agent_veto' else decision.get('reason'),
        'host_check': {'native_admission': admission, 'raw_native_evidence': copy.deepcopy(shadow),
                       'wrapped_review_failures': copy.deepcopy(report.get('wrapped_review_failures')),
                       'runtime_error': report.get('error'),
                       'native_veto_validation': copy.deepcopy(report.get('veto_evidence_validation')),
                       'scope': 'retain performed native checks; missing checks are unknown, never synthesized pass'},
        'fallback_reason': None if guided else admission,
        'expected_effect': geometry_effect if geometry_effect else fallback_effect if not guided else None,
        'model_expected_effect_hypothesis': decision.get('expected_effect'),
        'model_effect_applied': guided,
        'recheck': {'trigger': 'next_public_policy_observation', 'maximum_chunk_gap': 1,
                    'model_hypothesis': decision.get('recheck'),
                    'model_review_available': False if admission == 'call_budget_exhausted' else None},
        'action_ref': copy.deepcopy(action_ref),
        'observed_outcome': {'relation': 'pending', 'evidence': None},
        'holding_provenance': {'planner_protocol_held_false': True if shadow else None,
                               'status': 'assumed_empty' if shadow else 'unknown',
                               'observed_empty_confirmed': False,
                               'scope': 'static-scene assumed-empty simulation planner; no held-object/place authorization'},
    }


class GeometryEvidence:
    """Episode-local empirical evidence for a TCP geometry claim ONLY.

    The caller must transform public robot observations into the attested world
    frame; equal frame names without attestation cannot qualify a comparison.
    Does not evaluate a model-written arbitrary object/task effect hypothesis.
    """
    def __init__(self, threshold_m=.001):
        if not math.isfinite(threshold_m) or threshold_m <= 0:
            raise ValueError('positive finite geometry threshold required')
        self.threshold_m = float(threshold_m)
        self.counts = {}
        self.pending = {}
        self.seen = set()

    def begin(self, decision_id, key, *, start_world_m, goal_world_m,
              frame_ref, observation_ref):
        if not decision_id or decision_id in self.seen or not isinstance(key, str) or not key:
            raise ValueError('unique decision and explicit strategy/target key required')
        if not isinstance(frame_ref, str) or not frame_ref:
            raise ValueError('attested world frame required')
        start, goal = _point(start_world_m), _point(goal_world_m)
        self.seen.add(decision_id)
        self.pending[decision_id] = {'key': key, 'start': start,
                                    'goal': goal, 'frame_ref': frame_ref,
                                    'observation_ref': copy.deepcopy(observation_ref)}

    def observe(self, decision_id, *, current_world_m, frame_ref, observation_ref,
                frame_attested):
        p = self.pending[decision_id]
        before = self.counts.get(p['key'], dict(supported=0, contradicted=0, inconclusive=0)).copy()
        qualified = frame_attested is True and frame_ref == p['frame_ref']
        reduction = None
        relation = 'inconclusive'
        if qualified:
            now = _point(current_world_m)
            reduction = float(np.linalg.norm(p['start'] - p['goal']) - np.linalg.norm(now - p['goal']))
            if reduction > self.threshold_m:
                relation = 'supported'
            elif reduction < -self.threshold_m:
                relation = 'contradicted'
        self.pending.pop(decision_id)
        after = before.copy();after[relation] += 1;self.counts[p['key']] = after.copy()
        return {'decision_id': decision_id, 'relation': relation,
                'claim': 'observed selected-arm TCP distance to suggested goal decreases',
                'goal_error_reduction_m': reduction, 'frame_attested': qualified,
                'previous_observation_ref': p['observation_ref'],
                'observation_ref': copy.deepcopy(observation_ref),
                'trust': {'key': p['key'], 'before': before, 'after': after,
                          'kind': 'episode-local empirical evidence counts, not calibrated probability'},
                'scope': 'observed robot geometry only; not object outcome, consumed-prefix count, causal effect, grasp, contact, safety or task success'}

    def unresolved(self):
        return [{'decision_id': k, 'relation': 'pending', 'trust_updated': False}
                for k in self.pending]
