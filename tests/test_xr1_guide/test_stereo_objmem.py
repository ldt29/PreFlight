import numpy as np
import core
from stereo_objmem import StereoObjectMemory

def test_observed_target_tracks_base_motion_and_decays(monkeypatch):
    m=StereoObjectMemory.__new__(StereoObjectMemory);m.prompt='a drinking straw.';m.interval=4;m.step=0;m.entry=None;m.world_point=None
    m.detect=lambda image:[{'center':[128,128],'score':.8}]
    monkeypatch.setattr(core,'triangulate',lambda l,r:{'xyz_base':[.4,0,.8],'ray_gap_m':.01})
    obs={core.CAMERAS['left']:np.zeros((256,256,3)),core.CAMERAS['right']:np.zeros((256,256,3)),core.STATE_KEYS[3]:np.zeros(3),core.STATE_KEYS[4]:np.array([0,0,0,1])}
    first=m.update(obs,0);assert first['source']=='observed' and first['confidence']>.6
    obs[core.STATE_KEYS[3]]=np.array([.03,0,0]);second=m.update(obs,16)
    assert second['source']=='inferred' and np.allclose(second['center'],[.37,0,.8]) and second['confidence']<first['confidence']
    obs[core.STATE_KEYS[4]]=np.array([0,0,np.sqrt(.5),np.sqrt(.5)]);third=m.update(obs,32)
    assert np.allclose(third['center'],[0,-.37,.8],atol=1e-6)
