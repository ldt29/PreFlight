"""v3 G1 squared endpoint-point cost through Dojo's differentiable X5 decoder.

This module supplies no perception, phase, identity or safety verdict. The
existing native output transform and action/planner/execution checks still
qualify proposals. See PROVEN_BASIS.md; no G2 or generated reward program.
"""
import numpy as np
import jax
import jax.numpy as jnp
from pi05_action_decode import decode_actions
from pi05_x5_fk import matmul
from preflight import select_sampling


def bounded_approach_target(tcp_world_m, keypoint_world_m, *, max_step_m=.04,
                            stand_off_m=.02, tracking_margin_m=.007):
    tcp = np.asarray(tcp_world_m, float)
    point = np.asarray(keypoint_world_m, float)
    if tcp.shape != (3,) or point.shape != (3,) or not np.isfinite([tcp, point]).all():
        raise ValueError('finite world TCP/keypoint required')
    if (not np.isfinite([max_step_m, stand_off_m, tracking_margin_m]).all() or
            not 0 < max_step_m <= .06 or stand_off_m <= 0 or tracking_margin_m < 0):
        raise ValueError('registered approach limits required')
    distance = float(np.linalg.norm(point - tcp))
    remaining = distance - stand_off_m - tracking_margin_m
    if remaining < .001:
        return {'status': 'native_handoff', 'reason': 'at_or_inside_approach_boundary',
                'original_keypoint_world_m': point.tolist(), 'effective_target_world_m': None}
    step = min(float(max_step_m), remaining)
    target = tcp + (point - tcp) * (step / distance)
    return {'status': 'bounded_approach', 'original_keypoint_world_m': point.tolist(),
            'effective_target_world_m': target.tolist(), 'requested_tcp_step_m': step,
            'stand_off_m': float(stand_off_m), 'tracking_margin_m': float(tracking_margin_m),
            'scope': 'Geometric condition only; no grasp, identity, reachability or collision pass.'}


def make_point_flow_cost(*, arm, horizon, state, q01, q99, base, tcp_offset,
                         target_world_m, fk, chain, axes='xyz', z_weight=1., temporal='endpoint'):
    if temporal not in ('endpoint','prefix_mean') or (temporal!='endpoint' and axes!='xyz'):
        raise ValueError('registered point-cost temporal support required')
    if z_weight not in (1., .1) or (z_weight != 1. and axes != 'xyz'):
        raise ValueError('registered full-point vertical weight required')
    if axes not in ('xyz', 'xy'):
        raise ValueError('registered world point-cost axes required')
    if arm not in ('left', 'right') or type(horizon) is not int or horizon < 1:
        raise ValueError('explicit selected arm and executed horizon required')
    start = 0 if arm == 'left' else 7
    state, lo, hi, root, offset, target = map(jnp.asarray,
        (state, q01, q99, base, tcp_offset, target_world_m))
    if (state.shape != (14,) or lo.shape != (14,) or hi.shape != (14,) or
            root.shape != (4, 4) or offset.shape != (3,) or target.shape != (3,)):
        raise ValueError('point cost frame/decoder shape')
    root = jax.lax.stop_gradient(root)
    target = jax.lax.stop_gradient(target)
    homogeneous_offset = jnp.r_[offset, jnp.ones((1,))]

    def cost(normalized_actions):
        if (normalized_actions.ndim != 3 or normalized_actions.shape[0] != 1 or
                normalized_actions.shape[1] < horizon or normalized_actions.shape[2] < 14):
            raise ValueError('point cost action shape')
        physical = decode_actions(normalized_actions[0, :horizon], state, lo, hi)
        if temporal == 'prefix_mean':
            # Existing point cost on every executed proposal step; no new
            # controller, generated waypoint or gradient through the VLA.
            points = jnp.stack([matmul(matmul(root, fk(physical[i, start:start+6], chain)), homogeneous_offset)[:3] for i in range(horizon)])
            return jnp.mean(jnp.sum(jnp.square(points-target)*jnp.asarray([1.,1.,z_weight]),axis=-1))
        endpoint = matmul(matmul(root, fk(physical[-1, start:start+6], chain)), homogeneous_offset)[:3]
        residual = endpoint - target
        squared = jnp.square(residual if axes == 'xyz' else residual[:2])
        return jnp.sum(squared * jnp.asarray([1., 1., z_weight])) if axes == 'xyz' and z_weight != 1. else jnp.sum(squared)
    return cost


def select_point_sample(candidate, strength, sample):
    """Exact caller-owned zero/no-resampling path; native tests remain required."""
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not np.isfinite(strength) or strength < 0:
        raise ValueError('finite nonnegative fixed strength required')
    return select_sampling(candidate, strength, sample)
