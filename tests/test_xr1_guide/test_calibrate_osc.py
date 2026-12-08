import pytest
from calibrate_osc import evaluate

def test_recovers_gain_with_stationary_base():
    rows=[];pos=0.
    for i in range(12):
        if i:pos+=.05*.4
        rows.append({'step':i+1,'phase':'native','action':[1.]+[0.]*11,'ee':[pos,0,0],'base':[0,0,0]})
    result=evaluate(rows)
    assert abs(result['gain']-.4)<1e-8
    assert result['test_mean_error_m']<1e-8
    assert result['zero_motion_test_mean_error_m']>.019

def test_refuses_uninformative_commands():
    rows=[{'step':i,'phase':'native','action':[0.]*12,'ee':[0,0,0],'base':[0,0,0]} for i in range(8)]
    with pytest.raises(ValueError):evaluate(rows)
