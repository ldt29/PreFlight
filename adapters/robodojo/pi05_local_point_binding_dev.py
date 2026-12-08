"""Bind DEV point proposals to exact current parent and RGB-D observation.

This creates selectable semantic hypotheses only. It does not verify object or
part identity, alter admission checks, or authorize robot actions.
"""
import copy,hashlib,json
import numpy as np
from pi05_rgbd_packet import array_ref
from pi05_depth_geometry import depth_target
from pi05_v15_marks import current_support


def bind(proposal,frames,parent_id,points):
    proposal=copy.deepcopy(proposal)
    matches=[m for m in proposal['marks'] if m['mark_id']==parent_id]
    if len(matches)!=1:raise ValueError('exact current parent required')
    parent=matches[0];view=parent['view'];parent_mask=np.asarray(parent['mask'],bool)
    digest=hashlib.sha256(parent_mask.tobytes()).hexdigest()
    if digest!=parent['mask_sha256']:raise ValueError('parent bytes changed')
    for v in ('cam_head','cam_left_wrist','cam_right_wrist'):
        for k,value in frames[v].items():
            if array_ref(value)!=proposal['inputs'][v][k]:raise ValueError('current sensor bytes changed')
    existing={m['mark_id'] for m in proposal['marks']};next_id=max([int(i) for i in existing]+[0])+1
    added=[]
    for row in points:
        mask=np.asarray(row['mask'],bool);pixel=np.asarray(row['pixel_xy'],float)
        if row['parent_mask_sha256']!=digest or mask.shape!=parent_mask.shape or np.any(mask & ~parent_mask):
            raise ValueError('point not bound to parent')
        if hashlib.sha256(mask.tobytes()).hexdigest()!=row['mask_sha256']:
            raise ValueError('point mask bytes changed')
        x,y=np.rint(pixel).astype(int)
        if not (1<=x<mask.shape[1]-1 and 1<=y<mask.shape[0]-1 and mask[y-1:y+2,x-1:x+2].all()):
            raise ValueError('three-by-three point support required')
        frame=frames[view];point=depth_target(frame['depth_m'],pixel,frame['intrinsic'],np.linalg.inv(frame['world_from_optical']))
        mark={'mark_id':str(next_id),'view':view,'support_kind':'current_parent_local_point',
              'mask':mask.copy(),'mask_sha256':row['mask_sha256'],'parent_mask_sha256':digest,
              'parent_mark_id':parent_id,'area':int(mask.sum()),'mask_score':parent['mask_score'],
              'pixel_xy':pixel.tolist(),'raw_world_m':point['world_xyz'],'depth_measurement':point,
              'point_rule':'current three-by-three parent-contained image point',
              'part_rule':'candidate only; semantic identity and part must be rechecked'}
        current_support(frames,mark,np.asarray(point['world_xyz']))
        proposal['marks'].append(mark);added.append(mark);next_id+=1
    payload={'original_proposal_set_ref':proposal['proposal_set_ref'],'observation_ref':proposal['observation_ref'],
             'parent_mark_id':parent_id,'parent_sha256':digest,'candidate_mask_sha256':[m['mask_sha256'] for m in added]}
    proposal['proposal_set_ref']=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()
    return proposal,added
