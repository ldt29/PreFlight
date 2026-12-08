"""Discrete host actuator binding; no semantic target selection or VLM vectors."""
import numpy as np


def bind_arm(state,current,candidate,point):
    state=np.asarray(state,float);current=np.asarray(current,float);candidate=np.asarray(candidate,float);point=np.asarray(point,float)
    if state.shape!=(14,) or current.shape!=(2,3) or candidate.ndim!=3 or candidate.shape[1:]!=(2,3) or point.shape!=(3,) or not all(np.isfinite(v).all() for v in (state,current,candidate,point)):
        raise ValueError('bound native state/path/point required')
    if np.min(state[[6,13]])<.9:return None,{'reason':'public_grippers_not_open'}
    rows=[]
    for i,arm in enumerate(('left','right')):
        start=float(np.linalg.norm(current[i]-point));end=float(np.linalg.norm(candidate[-1,i]-point))
        rows.append({'arm':arm,'current_distance_m':start,'native_endpoint_distance_m':end,'native_progress_m':start-end,'eligible':start-end>=.001 and end>.027})
    valid=[r for r in rows if r['eligible']]
    chosen=min(valid,key=lambda r:(r['native_endpoint_distance_m'],r['arm'])) if valid else None
    return chosen['arm'] if chosen else None,{'reason':'native_public_approach_binding' if chosen else 'native_candidate_approach_unavailable','candidates':rows,'scope':'Host discrete actuator binding from selected mark and public native geometry; no different target or authored action.'}
