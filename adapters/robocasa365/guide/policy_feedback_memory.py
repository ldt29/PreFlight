"""Episode-local intervention records; inputs must already be policy-visible.

This storage component does not decide, infer, access an environment, or
establish that an observation caused a change. Callers own provenance and
must never pass evaluator or simulator-private data.
"""
from copy import deepcopy
import math


class FeedbackMemory:
    def __init__(self):
        self._records = []
        self._pending = None

    def begin(self, *, step, candidate_seed, candidate, decision, executed, guide):
        if self._pending is not None:
            raise ValueError('previous action block has no observation')
        if type(step) is not int or step < 0 or type(candidate_seed) is not int or candidate_seed < 0:
            raise ValueError('invalid step or seed')
        def action_block(value):
            if len(value) != 16 or any(len(row) != 12 for row in value):
                raise ValueError('expected 16x12 action block')
            block = [[float(x) for x in row] for row in value]
            if not all(math.isfinite(x) for row in block for x in row):
                raise ValueError('nonfinite action')
            return block
        c, e = action_block(candidate), action_block(executed)
        if not isinstance(decision, dict) or not isinstance(guide, dict):
            raise ValueError('decision and guide must be dictionaries')
        self._pending = dict(step=step, candidate_seed=candidate_seed, candidate=c,
                             decision=deepcopy(decision), executed=e, guide=deepcopy(guide),
                             max_abs_action_delta=max(abs(x-y) for a,b in zip(c,e) for x,y in zip(a,b)))

    def observe(self, *, step, observation_reference, consequence, confidence):
        if self._pending is None or type(step) is not int or step <= self._pending['step']:
            raise ValueError('no prior block or invalid observation step')
        if not isinstance(observation_reference, str) or not observation_reference:
            raise ValueError('observation provenance required')
        if not isinstance(consequence, str) or not consequence:
            raise ValueError('observation description required')
        confidence = float(confidence)
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('invalid confidence')
        record = self._pending
        record['next_observation'] = dict(step=step, source=observation_reference,
                                          consequence=consequence, confidence=confidence)
        self._records.append(record)
        self._pending = None

    def snapshot(self):
        return deepcopy(self._records)
