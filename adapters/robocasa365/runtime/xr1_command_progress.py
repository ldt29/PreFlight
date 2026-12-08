"""Compact observed EE progress relative to a commanded waypoint."""
import json,math

def summarize(record):
    if not isinstance(record,dict):return {'status':'unavailable'}
    guide=record.get('guide') or {};observation=record.get('next_observation') or {}
    try:
        consequence=observation.get('consequence')
        obs=json.loads(consequence) if isinstance(consequence,str) else consequence
        target=guide['target'];before=obs['ee_base_before'];after=obs['ee_base_after']
        if any(not isinstance(v,(list,tuple)) or len(v)!=3 for v in (target,before,after)):raise ValueError()
        vectors=[[float(x) for x in v] for v in (target,before,after)]
        if not all(math.isfinite(x) for v in vectors for x in v):raise ValueError()
        target,before,after=vectors
        return {'status':'observed_robot_motion','distance_before_m':math.dist(before,target),
                'distance_after_m':math.dist(after,target),'ee_motion_m':math.dist(before,after),
                'scope':'relative to commanded waypoint only; not object motion, contact, identity, causal effect or success'}
    except (KeyError,TypeError,ValueError,OverflowError,json.JSONDecodeError):
        return {'status':'unavailable'}
