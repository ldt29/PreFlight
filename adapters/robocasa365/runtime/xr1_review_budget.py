"""Pace localization reviews across an episode without changing admission checks.

This is a soft allocation of an unchanged hard call budget. Dependent geometry,
identity and holding checks remain governed by the planner's hard cap.
"""


def review_budget(step, horizon, attempts, max_calls, *, priority=False):
    for value in (step, horizon, attempts, max_calls):
        if type(value) is not int:
            raise ValueError('review budget counters must be integers')
    if step < 0 or horizon < 1 or attempts < 0 or max_calls < 1 or type(priority) is not bool:
        raise ValueError('invalid review budget counters')
    burst = min(32, max_calls)
    released = burst + (max_calls - burst) * min(step, horizon) // horizon
    allowed = attempts < max_calls and (priority or attempts < released)
    reason = ('hard_call_budget_exhausted' if attempts >= max_calls else
              'priority_event' if priority else
              'released_budget_available' if allowed else 'review_budget_deferred')
    return {'allowed': allowed, 'reason': reason, 'released_calls': released,
            'spent_attempts': attempts, 'hard_call_cap': max_calls,
            'configured_horizon': horizon,
            'scope': 'call scheduling only; observation age never rejects a decision; dependent checks retain the hard cap'}
