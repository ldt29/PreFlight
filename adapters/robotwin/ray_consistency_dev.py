"""Fail-closed triangulation of publicly grounded camera pixels, DEV only."""
import numpy as np
from target_stability_dev import words

def ray(pixel, K, E):
    uv=np.asarray(pixel,float); K=np.asarray(K,float); E=np.asarray(E,float)
    if uv.shape!=(2,) or K.shape!=(3,3) or E.shape!=(3,4) or not all(np.isfinite(x).all() for x in (uv,K,E)):
        raise ValueError('invalid camera')
    R=E[:,:3]
    if np.linalg.norm(R.T@R-np.eye(3))>1e-3 or abs(np.linalg.det(R)-1)>1e-3: raise ValueError('invalid rotation')
    o=np.linalg.solve(R,-E[:,3]); d=np.linalg.solve(R,np.linalg.solve(K,np.r_[uv,1.])); d/=np.linalg.norm(d)
    return o,d

def triangulate(views):
    head=next((v for v in views if v.get('camera')=='head' and 'ray_origin' in v),None)
    detail={'reason':'no_head_ray','pairs':[]}
    if head is None or not words(head.get('label','')): return None,detail
    valid=[]
    for v in views:
        if v.get('camera') not in ('left_wrist','right_wrist') or 'ray_origin' not in v: continue
        row={'camera':v['camera']}; detail['pairs'].append(row)
        if not words(v.get('label','')) or not (words(head['label']) & words(v['label'])):
            row['reason']='label_disagreement'; continue
        o=np.array(head['ray_origin']); d=np.array(head['ray_direction']); p=np.array(v['ray_origin']); e=np.array(v['ray_direction'])
        angle=float(np.linalg.norm(np.cross(d,e))); row['sin_angle']=angle
        if angle < np.sin(np.deg2rad(5)): row['reason']='small_ray_angle'; continue
        t=np.linalg.lstsq(np.column_stack((d,-e)),p-o,rcond=None)[0]
        a=o+t[0]*d; b=p+t[1]*e; residual=float(np.linalg.norm(a-b)); row.update(depths_m=t.tolist(),ray_gap_m=residual)
        if min(t)<=0 or max(t)>2: row['reason']='invalid_ray_depth'; continue
        if residual>.04: row['reason']='ray_gap'; continue
        row['reason']='consistent'; valid.append((a+b)/2)
    if not valid: return None,dict(detail,reason='no_consistent_wrist_ray')
    if len(valid)>1 and np.linalg.norm(valid[0]-valid[1])>.05: return None,dict(detail,reason='inconsistent_pair_estimates')
    return np.mean(valid,axis=0),dict(detail,reason='triangulated',point_world=np.mean(valid,axis=0).tolist())
