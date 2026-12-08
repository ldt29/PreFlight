"""Public FK relative correction check for separately gated stalled proposals."""
import numpy as np


def relation(candidate, guided, point, *, arm):
    c=np.asarray(candidate,float);g=np.asarray(guided,float);p=np.asarray(point,float)
    if c.shape!=g.shape or c.ndim!=3 or c.shape[1:]!=(2,3) or not len(c) or p.shape!=(3,) or arm not in ('left','right') or not all(np.isfinite(x).all() for x in (c,g,p)):
        raise ValueError('finite matching public FK paths required')
    side=0 if arm=='left' else 1;dc=np.linalg.norm(c[:,side]-p,axis=1);dg=np.linalg.norm(g[:,side]-p,axis=1);gain=dc-dg
    result={'minimum_prefix_target_error_improvement_m':float(gain.min()),'endpoint_target_error_improvement_m':float(gain[-1]),'minimum_guided_stand_off_m':float(dg.min()),'required_prefix_improvement_m':.001,'minimum_stand_off_m':.027}
    result['qualified']=bool(np.all(gain>=.001) and np.all(dg>.027))
    result['scope']='Relative to native only; guided path may still move away from measured start. No collision, identity or task-success guarantee.'
    return result
