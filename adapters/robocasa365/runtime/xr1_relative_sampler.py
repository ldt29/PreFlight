"""Existing G1 bounded strength search with registered relative-edit constraints."""
from copy import copy


def infer(guided, inputs, seed, condition, native, strength, confidence, bound=.1, max_strength=6.5):
    from xr1_bounded_retry import infer as bounded_infer
    class Projected:
        @property
        def last_guidance(self):
            return guided.last_guidance

        @last_guidance.setter
        def last_guidance(self, value):
            guided.last_guidance = value

        def infer(self, *args, **kwargs):
            result = guided.infer(*args, **kwargs)
            projected = copy(result)
            action = result.actions.clone()
            action[..., 0, :] = native.actions[..., 0, :]
            action[..., :, 3:] = native.actions[..., :, 3:]
            projected.actions = action
            return projected
    output, detail = bounded_infer(Projected(), inputs, seed, condition, native,
                                   strength, confidence, bound=bound, execution_horizon=16, max_strength=max_strength)
    detail.update(condition_family='relative_candidate_edit', execution_horizon=16,
                  first_action_native_exact=True, unaffected_dimensions_native_exact=True,
                  projection='after every guided sample, before bounds and nominal cost selection',
                  bound_normalized=bound)
    return output, detail
