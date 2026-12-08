from agent1_contract import TargetMemory, admit


def decision(**kw):
    value = dict(phase='grasp', target_id='cup', mode='G2', strength=.5,
                 rationale='visible target', completion_criterion='object lifted')
    value.update(kw)
    return value


def test_admission_and_grasp_gate():
    memory = TargetMemory()
    memory.update('cup', 'cup', 'base', [1, 0, 1], .8, 0, 'stereo')
    assert admit(decision(), memory, 0, False)[1] == 'accepted'
    assert admit(decision(phase='place'), memory, 0, False)[1] == 'grasp_unconfirmed'
    assert admit(decision(phase='place'), memory, 0, True)[1] == 'accepted'
    assert admit(decision(), memory, 1, False)[1] == 'unreliable_target'
    assert admit(decision(mode='none'), memory, 1, False)[1] == 'model_no_guidance'


def test_conflicting_evidence_disables_guide():
    memory = TargetMemory()
    memory.update('cup', 'cup', 'base', [1, 0, 1], .8, 0, 'stereo')
    memory.update('cup', 'cup', 'base', [2, 0, 1], .8, 0, 'stereo')
    assert memory.snapshot(0)['cup']['conflict']
    assert admit(decision(), memory, 0, False)[1] == 'unreliable_target'
