# SPDX-License-Identifier: Apache-2.0
# Native OpenPI pi0 flow loop, adapted from the existing isolated Dojo sampler.
# Original copyright 2024 Physical Intelligence. See licenses/OpenPI_Apache-2.0.txt.
# Modifications2026-11-11: v1.4 clean-cost late/adaptive bounded updates and traces.
# Guidance source attribution is in pi05_v14_schedule.py and V14_IMPLEMENTATION.md.
import einops
import jax
import jax.numpy as jnp
from openpi.models import model as _model
from openpi.models.pi0 import make_attn_mask
from openpi.shared import array_typing as at
from pi05_v14_schedule import step as v14_step

def sample_actions_v14(
    self,
    rng: at.KeyArrayLike,
    observation: _model.Observation,
    *,
    num_steps: int | at.Int[at.Array, ""] = 10,
    noise: at.Float[at.Array, "b ah ad"] | None = None,
    guidance_strength=0.,
    guidance_cost=None,
    max_grad_norm=1.,
) -> _model.Actions:
    observation = _model.preprocess_observation(None, observation, train=False)
    # note that we use the convention more common in diffusion literature, where t=1 is noise and t=0 is the target
    # distribution. yes, this is the opposite of the pi0 paper, and I'm sorry.
    dt = -1.0 / num_steps
    batch_size = observation.state.shape[0]
    if noise is None:
        noise = jax.random.normal(rng, (batch_size, self.action_horizon, self.action_dim))

    # first fill KV cache with a forward pass of the prefix
    prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
    prefix_attn_mask = make_attn_mask(prefix_mask, prefix_ar_mask)
    positions = jnp.cumsum(prefix_mask, axis=1) - 1
    _, kv_cache = self.PaliGemma.llm([prefix_tokens, None], mask=prefix_attn_mask, positions=positions)

    def step(carry):
        x_t, time, baseline, traces, index = carry
        suffix_tokens, suffix_mask, suffix_ar_mask, adarms_cond = self.embed_suffix(
            observation, x_t, jnp.broadcast_to(time, batch_size)
        )
        # `suffix_attn_mask` is shape (b, suffix_len, suffix_len) indicating how the suffix tokens can attend to each
        # other
        suffix_attn_mask = make_attn_mask(suffix_mask, suffix_ar_mask)
        # `prefix_attn_mask` is shape (b, suffix_len, prefix_len) indicating how the suffix tokens can attend to the
        # prefix tokens
        prefix_attn_mask = einops.repeat(prefix_mask, "b p -> b s p", s=suffix_tokens.shape[1])
        # `combined_mask` is shape (b, suffix_len, prefix_len + suffix_len) indicating how the suffix tokens (which
        # generate the queries) can attend to the full prefix + suffix sequence (which generates the keys and values)
        full_attn_mask = jnp.concatenate([prefix_attn_mask, suffix_attn_mask], axis=-1)
        assert full_attn_mask.shape == (
            batch_size,
            suffix_tokens.shape[1],
            prefix_tokens.shape[1] + suffix_tokens.shape[1],
        )
        # `positions` is shape (b, suffix_len) indicating the positions of the suffix tokens
        positions = jnp.sum(prefix_mask, axis=-1)[:, None] + jnp.cumsum(suffix_mask, axis=-1) - 1

        (prefix_out, suffix_out), _ = self.PaliGemma.llm(
            [None, suffix_tokens],
            mask=full_attn_mask,
            positions=positions,
            kv_cache=kv_cache,
            adarms_cond=[None, adarms_cond],
        )
        assert prefix_out is None
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])

        if guidance_cost is None:
            return x_t + dt * v_t, time + dt, baseline, traces, index+1
        updated, baseline, trace = v14_step(x_t, v_t, time, dt, guidance_strength,
            guidance_cost, baseline, gradient_cap=max_grad_norm)
        return updated, time + dt, baseline, traces.at[index].set(trace), index+1

    def cond(carry):
        x_t, time, baseline, traces, index = carry
        # robust to floating-point error
        return time >= -dt / 2

    x_0, _, _, traces, _ = jax.lax.while_loop(cond, step,
        (noise, 1.0, jnp.asarray(-1.), jnp.zeros((num_steps,8)), jnp.asarray(0)))
    return x_0, traces
