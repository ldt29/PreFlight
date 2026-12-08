import pytest
from distance_schedule import distance_factor

def test_distance_envelope():
    assert distance_factor(0)==0
    assert distance_factor(.05)==0
    assert distance_factor(.15)==pytest.approx(.5)
    assert distance_factor(.25)==1
    assert distance_factor(.5)==1
    with pytest.raises(ValueError):distance_factor(float('nan'))
