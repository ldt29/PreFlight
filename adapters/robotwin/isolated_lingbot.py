"""Request-scoped initial noise for a dedicated LingBot inference process.

The policy's normal preprocess, denoising and unnormalization remain in use.
Do not call the underlying policy concurrently or outside this adapter.
"""
from copy import deepcopy
from threading import Lock

import torch


class IsolatedLingBot:
    def __init__(self, policy):
        self.policy = policy
        self._lock = Lock()

    def infer(self, observation, seed):
        model = self.policy.vla.model
        with self._lock:
            original = model.sample_actions
            calls = 0

            def sample(images, img_masks, lang_tokens, lang_masks, state, *args, **kwargs):
                nonlocal calls
                calls += 1
                if calls != 1 or kwargs.get("noise") is not None:
                    raise RuntimeError("unexpected LingBot sampler invocation")
                generator = torch.Generator(device=state.device).manual_seed(int(seed))
                shape = (state.shape[0], model.config.n_action_steps, model.config.max_action_dim)
                kwargs["noise"] = torch.randn(shape, device=state.device, dtype=state.dtype, generator=generator)
                return original(images, img_masks, lang_tokens, lang_masks, state, *args, **kwargs)

            model.sample_actions = sample
            try:
                result = self.policy.infer(deepcopy(observation))
                if calls != 1:
                    raise RuntimeError("LingBot sampler was not invoked exactly once")
                return result
            finally:
                model.sample_actions = original
