"""Numeric observed relative motion of unverified image/depth hypotheses."""
import numpy as np

def summarize(previous,current):
    scope='unverified tracked image/depth surface and robot jaw-joint midpoint; not identity, contact, object motion, grasp, causality, or safety proof'
    if not isinstance(previous,dict) or not isinstance(current,dict):
        return {'status':'unavailable','reason':'no_adjacent_observation','scope':scope}
    if previous.get('role')!=current.get('role') or type(previous.get('chunk')) is not int or current.get('chunk')!=previous['chunk']+1:
        return {'status':'unavailable','reason':'role_or_temporal_gap','scope':scope}
    try:
        old=np.asarray(previous['surface_world_m'],float);new=np.asarray(current['surface_world_m'],float)
        if old.shape!=(3,) or new.shape!=(3,) or not np.isfinite(old).all() or not np.isfinite(new).all():raise ValueError('invalid surface')
        result={'status':'measured_unverified','role':current['role'],'source_chunks':[previous['chunk'],current['chunk']],'surface_delta_m':np.round(new-old,4).tolist(),'frames':[{'chunk':v['chunk'],'rgb_sha256':v.get('rgb_sha256'),'depth_sha256':v.get('depth_sha256'),'state_sha256':v.get('state_sha256'),'geometry_file':v.get('geometry_file'),'geometry_sha256':v.get('geometry_sha256')} for v in (previous,current)],'depth_source':'extra simulated head depth','arms':{},'scope':scope}
        for arm in ('left','right'):
            a=np.asarray(previous['jaws_world_m'][arm],float);b=np.asarray(current['jaws_world_m'][arm],float)
            if a.shape!=(3,) or b.shape!=(3,) or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError('invalid jaw')
            result['arms'][arm]={'jaw_delta_m':np.round(b-a,4).tolist(),'surface_relative_to_jaw_delta_m':np.round((new-b)-(old-a),4).tolist()}
        return result
    except (KeyError,TypeError,ValueError):
        return {'status':'unavailable','reason':'invalid_geometry','scope':scope}
