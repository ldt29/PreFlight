"""Experimental policy-camera-only stereo object table for GUIDE DEV."""
import numpy as np
from scipy.spatial.transform import Rotation

class StereoObjectMemory:
    def __init__(self,task,interval=4):
        from detector_client import DetectorClient
        prompts={'PickPlaceSinkToCounter':'an object in the sink.', 'CuttingToolSelection':'a cutting tool.', 'DeliverStraw':'a drinking straw.', 'MakeIceLemonade':'a lemon.', 'ArrangeTea':'a tea cup.'}
        if task not in prompts:raise ValueError('unregistered DEV task')
        self.prompt=prompts[task]
        self.interval=interval;self.step=0;self.entry=None;self.world_point=None
        self.detector=DetectorClient()

    def detect(self,array):
        return self.detector.detect(array,self.prompt)

    def update(self,obs,step):
        from core import CAMERAS,STATE_KEYS,triangulate
        base=np.asarray(obs[STATE_KEYS[3]],float);quat=np.asarray(obs[STATE_KEYS[4]],float)
        rotation=Rotation.from_quat(quat)
        if self.entry is not None and self.world_point is not None:
            xyz=rotation.inv().apply(self.world_point-base)
            self.entry={**self.entry,'center':xyz.tolist(),'confidence':self.entry['confidence']*.98,'source':'inferred'}
        if self.step%self.interval==0:
            left=self.detect(obs[CAMERAS['left']]);right=self.detect(obs[CAMERAS['right']]);candidates=[]
            for l in left:
                for r in right:
                    try:
                        geo=triangulate(l['center'],r['center']);xyz=np.asarray(geo['xyz_base'],float)
                        if not np.isfinite(xyz).all() or np.linalg.norm(xyz)>3:continue
                        confidence=min(l['score'],r['score'])*max(0.,1.-geo['ray_gap_m']/.08)
                        candidates.append((confidence,xyz,geo['ray_gap_m']))
                    except (ValueError,np.linalg.LinAlgError):continue
            if candidates:
                confidence,xyz,gap=max(candidates,key=lambda x:x[0]);self.entry={'id':'target','label':self.prompt,'center':xyz.tolist(),'confidence':float(confidence),'ray_gap_m':float(gap),'source':'observed','last_seen_step':int(step)};self.world_point=base+rotation.apply(xyz)
            elif self.entry is not None:
                self.entry={**self.entry,'confidence':self.entry['confidence']*.5,'source':'inferred'}
        self.step+=1
        return None if self.entry is None else dict(self.entry)
