"""Read-only adapter for a single native AGP stage; no simulator actions.

This is a development bridge, not a complete policy or a safety guarantee.
All timestamps use the same monotonic clock within the simulator process.
"""
from dataclasses import dataclass
import time
import numpy as np


@dataclass(frozen=True)
class Observation:
    observation_id: str
    timestamp: float
    starts: dict
    world_from_base: dict


def _transform(value):
    value = np.asarray(value, dtype=float)
    if value.shape != (4, 4) or not np.isfinite(value).all():
        raise ValueError('invalid transform')
    r = value[:3, :3]
    if not np.allclose(value[3], [0, 0, 0, 1], atol=1e-6) or not np.allclose(r.T @ r, np.eye(3), atol=1e-5) or not np.isclose(np.linalg.det(r), 1, atol=1e-5):
        raise ValueError('transform must be rigid and right-handed')
    return value


def prepare_guide(worker, observation, actions, *, horizon, policy_dt,
                  current_observation_id, simulator_fingerprint,
                  planner_public_scene_verified, stage_guard, max_age_s=1.0, clock=time.monotonic):
    """Prepare one native stage and map its prefix to the VLA action times.

    The caller must establish that the planner's scene uses only permitted
    information. The fingerprint remains evaluator-private and is never returned.
    This function must run on the simulator owner thread.
    """
    if planner_public_scene_verified is not True:
        raise ValueError('planner scene provenance not verified')
    if not callable(stage_guard):
        raise ValueError('explicit AGP stage guard required')
    if not isinstance(observation.observation_id, str) or not observation.observation_id:
        raise ValueError('missing observation id')
    if not np.isfinite(observation.timestamp):
        raise ValueError('invalid observation timestamp')
    age = clock() - observation.timestamp
    if current_observation_id() != observation.observation_id:
        raise ValueError('stale observation')
    if type(horizon) is not int or horizon < 1 or horizon > 1000 or not np.isfinite(policy_dt) or policy_dt <= 0 or not np.isfinite(worker.dt) or worker.dt <= 0:
        raise ValueError('invalid horizon or timestep')
    if not isinstance(actions, dict) or not actions or set(actions) - {'left', 'right'}:
        raise ValueError('invalid arms')
    if any(a.get('command') not in {'move_joints', 'move_ee', 'move_delta'} for a in actions.values()):
        raise ValueError('only geometric motion commands supported; gripper is unchanged')
    for arm in actions:
        state = observation.starts[arm]
        if np.asarray(state['joints']).shape != (6,) or not np.isfinite(state['joints']).all():
            raise ValueError('invalid joints')
        _transform(state['tcp'])
        _transform(observation.world_from_base[arm])
        if not np.isfinite(state['transit_velocity']) or state['transit_velocity'] <= 0:
            raise ValueError('invalid transit velocity')
    before = simulator_fingerprint()
    try:
        prepared = worker._prepare_stage(actions, starts=observation.starts)
        if not prepared.get('ok'):
            raise ValueError('native AGP preparation rejected: ' + str(prepared.get('error')))
        plans = prepared['plans']
        # Explicit starts suppress the original worker's online arm guard. The
        # caller must supply a guard adapted to the same observation snapshot.
        # It may add holds or reject, and must not execute simulator actions.
        guard = stage_guard(plans, observation)
        if not isinstance(guard, dict) or guard.get('ok') is not True:
            raise ValueError('AGP stage guard rejected or unavailable')
        preflight = worker._preflight_stage(plans)
        if any(preflight[arm].get('ok') is not True for arm in plans):
            raise ValueError('native AGP preflight rejected')
        output = {}
        times = (np.arange(horizon) + 1) * policy_dt
        for arm, plan in plans.items():
            points = np.asarray(plan['points'][:plan['run_samples']], dtype=float)
            start = np.asarray(plan['start'], dtype=float)
            if points.ndim != 2 or points.shape[1] != 6 or not len(points) or not np.isfinite(points).all():
                raise ValueError('invalid native AGP trajectory')
            q = np.vstack([start, points])
            source_times = np.arange(len(q)) * worker.dt
            joints = np.stack([np.interp(times, source_times, q[:, i]) for i in range(6)], axis=1)
            base = np.stack([_transform(worker._predicted_tcp(arm, x)) for x in joints])
            world = np.asarray(observation.world_from_base[arm]) @ base
            output[arm] = {'joints_rad': joints.tolist(), 'tcp_world': world.tolist(),
                           'native_samples': int(plan['run_samples']),
                           'native_full_samples': int(plan['full_samples']),
                           'command': plan['command']}
        if current_observation_id() != observation.observation_id:
            raise ValueError('observation expired during planning')
        return {'observation_id': observation.observation_id, 'observation_to_planning_start_s': float(age), 'observation_to_decision_s': float(clock() - observation.timestamp), 'age_guard_version': 'no_age_rejection_20261109', 'frame': 'world', 'units': 'm,rad,s',
                'sample_times_s': times.tolist(), 'stage_guard': guard, 'arms': output}
    finally:
        if simulator_fingerprint() != before:
            raise RuntimeError('simulator changed while preparing AGP guidance')
