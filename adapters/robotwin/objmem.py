"""Observation-only object memory. Inputs are robot observations, never simulator labels."""
from __future__ import annotations
import copy, math
from dataclasses import dataclass
import numpy as np

@dataclass
class Detection:
    label: str
    center: list
    extent: list
    embedding: list
    confidence: float
    state: str = 'on_surface'
    relation: str | None = None
    open_fraction: float | None = None

class ObjectMemory:
    def __init__(self, perception, distance=0.15, confirm=2, decay=0.9, movement=0.04):
        self.perception=perception; self.distance=distance; self.confirm=confirm
        self.decay=decay; self.movement=movement; self.table={}; self.log=[]
        self.next_id=1; self.step=-1; self.pending={}; self.updates=0
        self.last_change=0; self.proprio_history=[]; self.previous_gripper=None
        self.origins={}; self.open_origins={}; self.grip_offsets={}; self.empty_confirm=0; self._detector_pending={}; self._detector_step=-1; self._detector_result={}

    def _event(self, ident, name, step, **kw):
        self.log.append(dict(step=step,id=ident,type=name,**kw)); self.last_change=self.updates

    def _confirmed(self, key, value):
        old,n=self.pending.get(key,(None,0)); n=n+1 if old==value else 1
        self.pending[key]=(value,n)
        return n==self.confirm

    def update(self, step, rgb_views, proprio):
        if step<=self.step: raise ValueError('step must increase')
        detections=self.perception(rgb_views,proprio)
        return self.update_detections(step,detections,proprio)

    def update_detections(self, step, detections, proprio):
        if step<=self.step: raise ValueError('step must increase')
        self.step=step; self.updates+=1
        grip=proprio.get('gripper_position'); closed=proprio.get('gripper_closed')
        if grip is not None: self.proprio_history.append(np.asarray(grip,dtype=float)); self.proprio_history=self.proprio_history[-32:]
        assigned=set()
        for item in sorted(detections,key=lambda d:-d.confidence):
            d=item if isinstance(item,Detection) else Detection(**item)
            p=np.asarray(d.center,dtype=float); e=np.asarray(d.embedding,dtype=float)
            if grip is not None and closed is True and d.confidence>=0.7 and np.linalg.norm(p-np.asarray(grip))<0.06: d.state='held'
            if p.shape!=(3,) or not np.isfinite(p).all() or not 0<=d.confidence<=1: raise ValueError('invalid detection')
            best=None; cost=float('inf')
            for ident,old in self.table.items():
                if ident in assigned or old['label']!=d.label: continue
                dist=float(np.linalg.norm(p-np.asarray(old['center'])))
                if dist>self.distance: continue
                a=np.asarray(old['embedding']); denom=np.linalg.norm(a)*np.linalg.norm(e)
                appearance=1-float(np.dot(a,e)/denom) if denom>1e-9 and a.shape==e.shape else 1
                score=dist/self.distance+0.35*appearance
                if score<cost: best,cost=ident,score
            if best is None:
                best=str(self.next_id); self.next_id+=1
                self.table[best]=dict(id=best,label=d.label,center=p.tolist(),extent=list(d.extent),embedding=e.tolist(),state='on_surface' if d.state=='held' else d.state,relation=d.relation,open_fraction=d.open_fraction,last_seen_step=step,source='observed',confidence=d.confidence,visible=True)
                self.origins[best]=p.copy(); self.open_origins[best]=d.open_fraction; self.last_change=self.updates
                if d.state=='held': self._confirmed((best,'state'),'held')
            else:
                o=self.table[best]; prior=o['state']; position=np.asarray(o['center']); smooth=0.5*position+0.5*p
                o.update(center=smooth.tolist(),extent=list(d.extent),embedding=e.tolist(),last_seen_step=step,source='observed',confidence=d.confidence,visible=True)
                if d.state!=prior and self._confirmed((best,'state'),d.state):
                    o['state']=d.state; o['relation']=d.relation
                    event='picked' if d.state=='held' else 'placed' if prior=='held' else None
                    if event:
                        if d.state=='held' and grip is not None: self.grip_offsets[best]=smooth-np.asarray(grip)
                        self._event(best,event,step)
                elif d.state==prior: self.pending.pop((best,'state'),None)
                if d.open_fraction is not None:
                    old=self.open_origins[best]; o['open_fraction']=float(d.open_fraction)
                    if old is None: self.open_origins[best]=float(d.open_fraction)
                    elif d.open_fraction-old>0.1 and self._confirmed((best,'open'),True): self._event(best,'opened',step); self.open_origins[best]=float(d.open_fraction)
                    elif d.open_fraction-old<=0.1: self.pending.pop((best,'open'),None)
                # Motion needs explicit observation that the old position is empty.
                empty=best in proprio.get('visible_empty_ids',[])
                moved=np.linalg.norm(p-self.origins[best])>self.movement and empty
                if moved and self._confirmed((best,'moved'),True): self._event(best,'moved',step); self.origins[best]=p.copy()
                elif not moved: self.pending.pop((best,'moved'),None)
            assigned.add(best)
        for ident,o in self.table.items():
            if ident in assigned: continue
            o['visible']=False; o['confidence']*=self.decay; o['source']='inferred'
            if o['state']=='held' and grip is not None and closed is True: o['center']=(np.asarray(grip,dtype=float)+self.grip_offsets.get(ident,np.zeros(3))).tolist()
            # A view leaving the field of view is not evidence of disappearance.
            absent=ident in proprio.get('visible_empty_ids',[])
            if absent and self._confirmed((ident,'absent'),True): self._event(ident,'disappeared',step)
            elif not absent: self.pending.pop((ident,'absent'),None)
        self.previous_gripper=closed
        return self.snapshot()

    def pregrasp_pose(self, obj_id, approach, *, min_confidence, max_age):
        from mas_v1 import pregrasp_pose
        return pregrasp_pose(self, obj_id, approach, min_confidence=min_confidence, max_age=max_age)

    def score_chunk(self, chunk, obj_id, **kwargs):
        from mas_v1 import score_chunk
        return score_chunk(self, chunk, obj_id, **kwargs)

    def query(self, category=None, id=None, relation=None):
        return copy.deepcopy([o for o in self.table.values() if (category is None or o['label']==category) and (id is None or o['id']==str(id)) and (relation is None or o['relation']==relation or o['state']==relation)])
    def events(self,since_step=-1): return copy.deepcopy([e for e in self.log if e['step']>since_step])
    def snapshot(self): return {'step':self.step,'objects':copy.deepcopy(list(self.table.values())),'events':self.events()}

    def detectors(self, target_id, proprio, stall_updates=5, confidence=0.7):
        if self._detector_step==self.step: return copy.deepcopy(self._detector_result)
        target=self.table.get(str(target_id)); held=[o for o in self.table.values() if o['state']=='held' and o['confidence']>=confidence]
        closed=proprio.get('gripper_closed') is True
        target_ok=target is not None and target['confidence']>=confidence
        height_unchanged=target_ok and abs(target['center'][2]-self.origins[str(target_id)][2])<self.movement
        static=len(self.proprio_history)>=stall_updates and max(np.linalg.norm(x-self.proprio_history[-1]) for x in self.proprio_history[-stall_updates:])<0.01
        raw={'empty_grasp':bool(closed and target_ok and target['state']!='held' and height_unchanged),
             'wrong_object':bool(closed and held and all(o['id']!=str(target_id) for o in held)),
             'stall':bool(self.updates-self.last_change>=stall_updates and static),
             'dropped':bool(target_ok and target['state']!='held' and any(e['id']==str(target_id) and e['type']=='picked' for e in self.log) and any(e['id']==str(target_id) and e['type']=='disappeared' for e in self.log))}
        result={}
        for k,v in raw.items():
            n=self._detector_pending.get(k,0)+1 if v else 0;self._detector_pending[k]=n;result[k]=n>=self.confirm
        self._detector_step=self.step; self._detector_result=copy.deepcopy(result)
        return result
