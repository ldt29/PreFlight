"""Observation-only admission checks for a future model-driven XR1 guide.

This module deliberately has no simulator or model access. The caller must supply
fresh evidence and record the model response and any rejected decision.
"""
from dataclasses import dataclass, field
import math


@dataclass
class TargetMemory:
    entries: dict = field(default_factory=dict)

    def update(self, identity, label, frame, xyz, confidence, step, evidence):
        if not identity or not label or frame not in ('base', 'world'):
            raise ValueError('invalid identity, label or coordinate frame')
        if len(xyz) != 3 or not all(math.isfinite(float(x)) for x in xyz):
            raise ValueError('invalid position')
        if not 0 <= float(confidence) <= 1 or not evidence:
            raise ValueError('invalid confidence or evidence')
        previous = self.entries.get(identity)
        conflict = bool(previous and previous['frame'] == frame and
                        math.dist(previous['xyz'], xyz) > 0.15)
        self.entries[identity] = dict(identity=identity, label=label, frame=frame,
                                      xyz=list(map(float, xyz)), confidence=float(confidence),
                                      observed_step=int(step), evidence=evidence,
                                      conflict=conflict)

    def snapshot(self, step):
        return {key: {**value, 'age_steps': max(0, int(step)-value['observed_step'])}
                for key, value in self.entries.items()}


def admit(decision, memory, step, grasp_confirmed):
    """Return validated guide context or a reason for no guidance.

    Grasp confirmation is an independent observation-derived input, never a
    commanded gripper state or evaluator label. Refuse model-invented targets.
    """
    required = {'phase', 'target_id', 'mode', 'strength', 'rationale', 'completion_criterion'}
    if not isinstance(decision, dict) or not required <= decision.keys():
        return None, 'malformed_decision'
    if decision['phase'] not in ('observe', 'grasp', 'place', 'recover'):
        return None, 'invalid_phase'
    if decision['phase'] == 'place' and not grasp_confirmed:
        return None, 'grasp_unconfirmed'
    if decision['mode'] == 'none':
        return None, 'model_no_guidance'
    if decision['mode'] not in ('G1', 'G2'):
        return None, 'invalid_mode'
    target = memory.snapshot(step).get(decision['target_id'])
    if not target or target['frame'] != 'base':
        return None, 'target_missing_or_wrong_frame'
    # Base-frame coordinates cannot be reused after motion without a fresh transform.
    if target['age_steps'] != 0 or target['conflict'] or target['confidence'] < .3:
        return None, 'unreliable_target'
    try:
        strength = float(decision['strength'])
    except (TypeError, ValueError):
        return None, 'invalid_strength'
    if not math.isfinite(strength) or not 0 < strength <= 1:
        return None, 'invalid_strength'
    if not isinstance(decision['rationale'], str) or not decision['rationale'].strip() or not isinstance(decision['completion_criterion'], str) or not decision['completion_criterion'].strip():
        return None, 'missing_reason_or_criterion'
    return {'mode': decision['mode'], 'entry': {'id': target['identity'], 'label': target['label'],
            'center': target['xyz'], 'confidence': target['confidence'], 'source': 'agent1_memory', 'last_seen_step': target['observed_step']},
            'c0': .1, 'strength': strength}, 'accepted'
