import pytest
from policy_feedback_memory import FeedbackMemory


def test_feedback_requires_next_observation_and_is_copied():
    memory = FeedbackMemory()
    candidate = [[0.] * 12 for _ in range(16)]
    actual = [[0.] * 12 for _ in range(16)]
    actual[0][0] = .2
    memory.begin(step=0, candidate_seed=7, candidate=candidate, decision={'mode': 'G1'}, executed=actual, guide={'strength': .3})
    assert memory.snapshot() == []
    with pytest.raises(ValueError):
        memory.observe(step=0, observation_reference='camera', consequence='unchanged', confidence=.5)
    memory.observe(step=16, observation_reference='camera@16', consequence='target occluded', confidence=.4)
    record = memory.snapshot()[0]
    assert record['max_abs_action_delta'] == .2
    assert record['next_observation']['source'] == 'camera@16'
    record['decision']['mode'] = 'changed'
    assert memory.snapshot()[0]['decision']['mode'] == 'G1'


def test_bad_actions_and_overlapping_blocks_rejected():
    memory = FeedbackMemory()
    block = [[0.] * 12 for _ in range(16)]
    with pytest.raises(ValueError):
        memory.begin(step=0, candidate_seed=0, candidate=block[:-1], decision={}, executed=block, guide={})
    memory.begin(step=0, candidate_seed=0, candidate=block, decision={}, executed=block, guide={})
    with pytest.raises(ValueError):
        memory.begin(step=16, candidate_seed=1, candidate=block, decision={}, executed=block, guide={})
