"""Adapt AGP's stage-level two-arm clearance test to an observation snapshot.

This checks planned nominal commands only. It does not implement AGP's
per-step guard, contact-loss watcher, scene collision, or budget reserve.
"""
import numpy as np
from agp_plan_bridge import _transform


def make_stage_guard(geometry, gripper_fingers_m, held, *, v2=False):
    """Build a stage guard from public geometry and observation-derived state.

    Finger positions are conservative outer positions in metres, and held must
    be evidence-backed booleans. Reject unknown state rather than inferring a
    grasp from a close command. Geometry must have both world-from-base frames.
    """
    from agp_core.speed_profiles import guard_stage, GUARD_V2_MARGIN_M
    arms = ('left', 'right')
    if set(gripper_fingers_m) != set(arms) or set(held) != set(arms):
        raise ValueError('both arms need observable gripper state')
    if any(type(held[arm]) is not bool for arm in arms):
        raise ValueError('held state must be confirmed')
    fingers = {arm: float(gripper_fingers_m[arm]) for arm in arms}
    if any(not np.isfinite(x) or x < 0 or x > .044 for x in fingers.values()):
        raise ValueError('invalid gripper geometry')

    def check(plans, observation):
        measured = {}
        for arm in arms:
            q = np.asarray(observation.starts[arm]['joints'], dtype=float)
            if q.shape != (6,) or not np.isfinite(q).all():
                raise ValueError('both measured arm states are required')
            if not np.allclose(_transform(geometry.bases[arm]),
                               _transform(observation.world_from_base[arm]), atol=1e-6):
                raise ValueError('guard and observation base frames differ')
            measured[arm] = q.copy()
        kwargs = {'v2': v2}
        if v2:
            kwargs['margin'] = GUARD_V2_MARGIN_M
        result = guard_stage(geometry, arms, plans, measured, fingers, held, **kwargs)
        if not result.get('ok') or not result.get('checked'):
            return {'ok': False, 'reason': 'clearance rejected or unchecked'}
        delay = result.get('delay')
        if delay:
            arm, steps = delay['arm'], delay['steps']
            if arm not in plans or type(steps) is not int or steps < 1:
                raise ValueError('invalid AGP guard delay')
            plan = plans[arm]
            plan['points'] = [np.asarray(plan['start'], float).copy() for _ in range(steps)] + list(plan['points'])
            plan['full_samples'] += steps
            plan['run_samples'] += steps
            plan['ours_guard_delay'] = steps
        return {'ok': True, 'min_clearance_m': result['min_clearance_m'],
                'threshold_m': result['threshold_m'], 'delay': delay}

    return check
