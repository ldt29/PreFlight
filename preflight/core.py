"""A small, explicit core; benchmark runtimes own sensing and actual sampling.

Inputs are deliberately typed rather than passing through an environment object.
Nothing in this module reads simulator state, reward, or success.
"""
from dataclasses import dataclass, field
from math import isfinite
from typing import Callable, Mapping, Optional, Sequence


def _vector(v, n=3):
    return isinstance(v, (list, tuple)) and len(v) == n and all(
        isinstance(x, (int, float)) and not isinstance(x, bool) and isfinite(x) for x in v)


@dataclass(frozen=True)
class Candidate:
    actions: object
    seed: int
    policy_version: str
    frame: str
    units: str
    duration_s: float
    summary: Mapping
    overlay: object  # image with projected candidate, produced by the adapter

    def __post_init__(self):
        if not self.policy_version or not self.frame or not self.units or not isfinite(self.duration_s) or self.duration_s <= 0:
            raise ValueError('candidate provenance is incomplete')
        if not isinstance(self.summary, Mapping) or self.overlay is None:
            raise ValueError('candidate summary and overlay are required')


@dataclass(frozen=True)
class Observation:
    stamp_s: float
    frame: str
    ee_position_m: Sequence[float]
    images: Mapping
    proprioception: Mapping

    def __post_init__(self):
        if not isfinite(self.stamp_s) or not self.frame or not _vector(self.ee_position_m, 3):
            raise ValueError('invalid observation')


@dataclass(frozen=True)
class Decision:
    action: str  # vla, guide, reobserve
    reason: str
    observation_stamp_s: float
    target_id: Optional[str] = None
    arm: Optional[str] = None  # explicit, evidence-based selection; never inferred from motion
    point: Optional[Sequence[float]] = None
    frame: Optional[str] = None
    units: Optional[str] = None
    mode: str = 'none'
    strength: float = 0.0
    evidence: Mapping = field(default_factory=dict)
    expected_effect: str = ''
    recheck: str = ''


@dataclass
class Intervention:
    chunk_id: str
    decision: Decision
    executed_prefix: object
    observation_stamp_s: float
    outcome: Optional[str] = None  # supported, contradicted, inconclusive
    outcome_evidence: Optional[str] = None


class Memory:
    """Append-only episode memory; trust tracks observed outcomes, never success labels."""
    def __init__(self):
        self.interventions = []
        self.evidence = []

    def add_evidence(self, *, target_id, source, stamp_s, description, conflict=False):
        if not target_id or not source or not description or not isfinite(stamp_s):
            raise ValueError('evidence requires identity, source, time and description')
        self.evidence.append(dict(target_id=target_id, source=source, stamp_s=stamp_s,
                                  description=description, conflict=bool(conflict)))

    def record_execution(self, intervention):
        if any(item.chunk_id == intervention.chunk_id for item in self.interventions):
            raise ValueError('duplicate chunk')
        if intervention.outcome is not None or intervention.outcome_evidence is not None:
            raise ValueError('outcomes must come from a later observation')
        self.interventions.append(intervention)

    def observe_outcome(self, chunk_id, outcome, evidence, stamp_s):
        item = next((x for x in self.interventions if x.chunk_id == chunk_id), None)
        if item is None or item.outcome is not None or outcome not in ('supported', 'contradicted', 'inconclusive') or not evidence or not isfinite(stamp_s) or stamp_s <= item.observation_stamp_s:
            raise ValueError('outcome must have new, timestamped observational evidence')
        item.outcome, item.outcome_evidence = outcome, evidence

    def trust(self, target_id):
        # Empirical evidence counts, not calibrated success probabilities.
        rows = [x for x in self.interventions if x.decision.target_id == target_id]
        return {k: sum(x.outcome == k for x in rows) for k in ('supported', 'contradicted', 'inconclusive')}


def event_policy(*, conflict=False, identity_uncertain=False, drop=False, stale=False, periodic=False):
    """Re-observe for ambiguous evidence, otherwise call agent on events/period."""
    if conflict or identity_uncertain or drop:
        return 'reobserve'
    return 'call_agent' if periodic else 'reuse_with_logged_reason'


def validate(decision, observation, *, reachable: Callable, collision_free: Callable, max_age_s: float):
    """Fail closed when evidence or geometry is unknown. No grasp inference from closure."""
    if decision.action not in ('vla', 'guide', 'reobserve') or not decision.reason:
        return 'invalid_decision'
    # Observation age is telemetry, never an admission criterion.
    if decision.action != 'guide':
        return None if decision.mode == 'none' and decision.strength == 0 else 'invalid_off_decision'
    if not isinstance(decision.strength, (int, float)) or isinstance(decision.strength, bool) or not isfinite(decision.strength) or decision.strength <= 0:
        return 'invalid_strength'
    if decision.mode == 'none' or not decision.target_id or not _vector(decision.point):
        return 'invalid_target'
    if decision.frame != observation.frame or decision.units != 'm':
        return 'frame_or_units_mismatch'
    e = decision.evidence
    if decision.arm not in ('left', 'right') or not e.get('arm_selection_evidence'):
        return 'arm_selection_unverified'
    if e.get('identity_confirmed') is not True or e.get('conflict_resolved') is not True:
        return 'identity_or_conflict_unresolved'
    if e.get('phase') == 'place' and e.get('observable_grasp_confirmed') is not True:
        return 'grasp_unconfirmed'
    if reachable(decision.point) is not True:
        return 'unreachable'
    if collision_free(decision.point) is not True:
        return 'collision_unknown_or_invalid'
    return None


class Adapter:
    """Callbacks implement real benchmark operations; off never invokes the sampler."""
    modes = frozenset()
    def __init__(self, sample_guided):
        self.sample_guided = sample_guided

    def apply(self, candidate, decision, observation, *, reachable, collision_free, max_age_s):
        error = validate(decision, observation, reachable=reachable, collision_free=collision_free, max_age_s=max_age_s)
        if error:
            return candidate.actions, {'actual': 'vla', 'reason': error, 'lambda_applied': 0.0}
        if decision.action != 'guide':
            return candidate.actions, {'actual': 'vla', 'reason': decision.reason, 'lambda_applied': 0.0}
        if decision.mode not in self.modes:
            return candidate.actions, {'actual': 'vla', 'reason': 'unsupported_mode', 'lambda_applied': 0.0}
        guided = self.sample_guided(candidate, decision, observation)
        return guided, {'actual': 'guided', 'reason': decision.reason, 'lambda_applied': decision.strength}


class RoboTwinAdapter(Adapter):
    modes = frozenset(('G2', 'waypoint'))


class RoboCasaAdapter(Adapter):
    modes = frozenset(('flow_waypoint',))


class RoboDojoAdapter(Adapter):
    modes = frozenset(('agp_cost',))


def build_candidate(*, actions, seed, policy_version, frame, units, duration_s,
                    observation, summarizer, overlay_renderer):
    """Benchmark callbacks describe and render the *unexecuted* candidate.

    Renderer is responsible for camera calibration, visibility, and identifying
    the arm being rendered. Never infer the active arm from image side or motion.
    """
    summary = summarizer(actions, observation)
    overlay = overlay_renderer(actions, observation, summary)
    return Candidate(actions, seed, policy_version, frame, units, duration_s, summary, overlay)


def agent_request(*, instruction, observation, candidate, memory, include_candidate=True, include_feedback=True):
    """Build a bounded agent input; no environment/simulator object is accepted."""
    if not instruction:
        raise ValueError('instruction required')
    request = {'instruction': instruction, 'images': observation.images,
               'proprioception': observation.proprioception,
               'observation_stamp_s': observation.stamp_s,
               'evidence': list(memory.evidence)}
    if include_candidate:
        request['candidate'] = {'seed': candidate.seed, 'policy_version': candidate.policy_version,
                                'frame': candidate.frame, 'units': candidate.units,
                                'duration_s': candidate.duration_s, 'summary': candidate.summary,
                                'overlay': candidate.overlay}
    if include_feedback:
        request['interventions'] = [{'chunk_id': x.chunk_id, 'decision': x.decision,
                                     'executed_prefix': x.executed_prefix, 'outcome': x.outcome,
                                     'outcome_evidence': x.outcome_evidence}
                                    for x in memory.interventions]
    return request


def select_sampling(candidate_actions, strength, guided_sample):
    """Preserve the original candidate and RNG when guidance strength is zero."""
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not isfinite(strength) or strength < 0:
        raise ValueError('invalid sampling strength')
    return candidate_actions if strength == 0 else guided_sample()
