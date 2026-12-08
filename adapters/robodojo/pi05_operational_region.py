"""Training-free approach-region costs, not collision or contact certification."""
import numpy as np
import jax.numpy as jnp


def validate_region(radius_m, evidence):
    if isinstance(radius_m, bool) or not isinstance(radius_m, (int, float)):
        raise ValueError("invalid_region_radius")
    if not np.isfinite(radius_m) or not .003 <= radius_m <= .02:
        raise ValueError("region_radius_outside_bounds")
    if not isinstance(evidence, str) or not evidence.strip():
        raise ValueError("missing_region_evidence")
    return float(radius_m)


def region_distance(point, center, radius):
    # Stable derivative even when the point is exactly at the center.
    delta = jnp.asarray(point) - jnp.asarray(center)
    distance = jnp.sqrt(jnp.sum(delta * delta) + 1e-12)
    return jnp.maximum(distance - radius, 0.)


def operational_cost(positions, rotations, joints, reference_rotations,
                     reference_joints, center, radius):
    """Metric region plus preservation of the candidate's orientation and motion.

    References must be stopped before differentiation by the sampler. Scales and
    weights are frozen DEV parameters. The region is an agent hypothesis.
    """
    goal = (region_distance(positions[-1], center, radius) / .01) ** 2
    # Chordal rotation distance: ||R-Rref||_F^2 / 2 approximates angle^2.
    orientation = jnp.mean(jnp.sum(
        (rotations - reference_rotations) ** 2, axis=(-2, -1))) / (2 * .15 ** 2)
    deviation = joints - reference_joints
    keep = jnp.mean((deviation / .05) ** 2)
    # Penalize changes to candidate increments, including short horizons.
    smooth = jnp.mean((jnp.diff(deviation, axis=0) / .05) ** 2) if joints.shape[0] > 1 else jnp.asarray(0.)
    return goal + .1 * orientation + .02 * keep + .01 * smooth


def rotation_drift_rad(rotations, reference_rotations):
    r = np.asarray(rotations, float)
    ref = np.asarray(reference_rotations, float)
    relative = np.swapaxes(ref, -1, -2) @ r
    cosine = (np.trace(relative, axis1=-2, axis2=-1) - 1.) / 2.
    return np.arccos(np.clip(cosine, -1., 1.))
