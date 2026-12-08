"""AGP trajectory loss through the actual Pi05 decoder and X5 FK interface."""
import jax
import jax.numpy as jnp
import math
from pi05_action_decode import decode_actions
from agp_trajectory_cost import trajectory_cost, validate_reference
from preflight import select_sampling


def make_agp_flow_cost(*, arm, horizon, state, q01, q99, base, tcp_offset,
                       candidate, reference_positions, fk, chain, radius_m=.01):
    if arm not in ('left','right') or type(horizon) is not int or horizon < 1:
        raise ValueError('invalid arm or horizon')
    start = 0 if arm == 'left' else 7
    state, q01, q99, base = map(jnp.asarray, (state, q01, q99, base))
    offset = jnp.r_[jnp.asarray(tcp_offset), jnp.ones((1,))]
    reference_positions = jax.lax.stop_gradient(jnp.asarray(reference_positions))
    reference_actions = jax.lax.stop_gradient(jnp.asarray(candidate))
    if reference_actions.ndim != 3 or reference_actions.shape[0] != 1 or reference_actions.shape[1] < horizon or reference_positions.shape != (horizon,3):
        raise ValueError('candidate or reference shape mismatch')
    ref_joints = decode_actions(reference_actions[0,:horizon], state, q01, q99)[:,start:start+6]
    ref_joints = jax.lax.stop_gradient(ref_joints)

    def cost(normalized_actions):
        joints = decode_actions(normalized_actions[0,:horizon], state, q01, q99)[:,start:start+6]
        transforms = jax.vmap(lambda q: base @ fk(q,chain))(joints)
        positions = (transforms @ offset)[:,:3]
        return trajectory_cost(positions, joints, reference_positions, ref_joints, radius_m=radius_m)
    return cost


def sample_agp_actions(model, rng, observation, *, noise, candidate, guide, arm,
                       horizon, policy_dt, state, q01, q99, base, tcp_offset,
                       fk, chain, strength, expected_observation_id, max_grad_norm=1., radius_m=.01):
    """Invoke the generated full OpenPI sampler with a validated AGP prefix.

    This creates a proposed action tensor only. It merges unselected dimensions
    back from the candidate; runtime physical checks and simulator execution
    remain the caller's responsibility.
    """
    from pi05_guided_sampler import sample_actions_guided
    if not isinstance(expected_observation_id,str) or not expected_observation_id or guide.get('observation_id') != expected_observation_id:
        raise ValueError('guide observation does not match current observation')
    if not isinstance(guide.get('stage_guard'),dict) or guide['stage_guard'].get('ok') is not True:
        raise ValueError('guide lacks successful stage guard')
    for name,value,lo,hi in (('strength',strength,0.,10.),('max_grad_norm',max_grad_norm,1e-6,10.),('radius_m',radius_m,.003,.02)):
        if isinstance(value,bool) or not isinstance(value,(int,float)) or not math.isfinite(value) or not lo<=value<=hi:
            raise ValueError('invalid '+name)
    if strength == 0:
        return select_sampling(candidate, strength, lambda: None)
    positions = validate_reference(guide, arm, horizon, policy_dt)
    cost = make_agp_flow_cost(arm=arm, horizon=horizon, state=state, q01=q01, q99=q99,
                              base=base, tcp_offset=tcp_offset, candidate=candidate,
                              reference_positions=positions, fk=fk, chain=chain, radius_m=radius_m)
    guided = select_sampling(candidate, strength, lambda: sample_actions_guided(model, rng, observation, noise=noise, guidance_strength=strength,
                                   guidance_cost=cost, max_grad_norm=max_grad_norm))
    return merge_selected_arm(candidate, guided, arm=arm, horizon=horizon)


def merge_selected_arm(candidate, guided, *, arm, horizon):
    """Keep only selected-arm joint changes in the executed candidate prefix.

    Model dynamics couple action channels, so zero direct gradient on other
    dimensions does not guarantee that an entire sampling pass preserves them.
    This projection is not a physical limit or collision check.
    """
    if arm not in ('left','right') or type(horizon) is not int or horizon < 1:
        raise ValueError('invalid arm or horizon')
    c=jnp.asarray(candidate);g=jnp.asarray(guided)
    if c.ndim!=3 or c.shape != g.shape or c.shape[0]!=1 or c.shape[1]<horizon or c.shape[2]<14:
        raise ValueError('invalid action shape')
    start=0 if arm=='left' else 7
    return c.at[0,:horizon,start:start+6].set(g[0,:horizon,start:start+6])
