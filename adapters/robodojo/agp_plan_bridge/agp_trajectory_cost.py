"""Differentiable AGP prefix guidance; research prototype, no safety guarantee."""
import numpy as np
import jax.numpy as jnp


def validate_reference(guide, arm, horizon, policy_dt):
    """Validate bridge units, frame and timeline before using it in a sampler."""
    if guide.get('frame') != 'world' or guide.get('units') != 'm,rad,s':
        raise ValueError('unsupported guide frame or units')
    if type(horizon) is not int or horizon < 1 or not np.isfinite(policy_dt) or policy_dt <= 0:
        raise ValueError('invalid policy timing')
    stamps = np.asarray(guide['sample_times_s'], dtype=float)
    frames = np.asarray(guide['arms'][arm]['tcp_world'], dtype=float)
    if stamps.shape != (horizon,) or frames.shape != (horizon, 4, 4):
        raise ValueError('reference horizon mismatch')
    if not np.isfinite(stamps).all() or not np.isfinite(frames).all():
        raise ValueError('nonfinite reference')
    if not np.allclose(stamps, np.arange(1, horizon+1)*policy_dt, atol=1e-6):
        raise ValueError('reference timing mismatch')
    rotations = frames[:, :3, :3]
    if not np.allclose(frames[:, 3], [0, 0, 0, 1], atol=1e-6) or not np.allclose(np.swapaxes(rotations, 1, 2) @ rotations, np.eye(3), atol=1e-5) or not np.allclose(np.linalg.det(rotations), 1, atol=1e-5):
        raise ValueError('invalid reference transforms')
    return frames[:, :3, 3].copy()


def trajectory_cost(positions, joints, reference_positions, candidate_joints, *, radius_m=.01):
    """Match the AGP TCP prefix softly while preserving the VLA joint motion.

    This intentionally does not modify or supply gripper commands. References
    must be frozen by the calling sampler; goal and all inputs share world frame.
    """
    delta = positions - reference_positions
    distance = jnp.sqrt(jnp.sum(delta*delta, axis=-1) + 1e-12)
    residual = jnp.maximum(distance-radius_m, 0.)
    deviation = joints-candidate_joints
    keep = jnp.mean((deviation/.05)**2)
    smooth = jnp.mean((jnp.diff(deviation,axis=0)/.05)**2) if joints.shape[0] > 1 else jnp.asarray(0.)
    return jnp.mean((residual/.01)**2) + .02*keep + .01*smooth
