"""Repair a bounded ordinary proposal that fails original-point endpoint progress.

This produces a proposal only. The existing action, stage, geometry and
per-command execution guards remain responsible for authorization.
"""
import numpy as np
from pi05_prefix_refinement_dev import refine


def refine_failed_endpoint(native, proposed, *, arm, target, paths, zero_exact):
    c=np.asarray(native); g=np.asarray(proposed); p=np.asarray(target)
    if c.shape!=g.shape or c.ndim!=2 or c.shape[1]!=14 or not len(c) or arm not in ('left','right') or p.shape!=(3,) or not all(np.isfinite(x).all() for x in (c,g,p)):
        raise ValueError('finite native/proposed prefixes and target required')
    if not zero_exact or np.array_equal(c,g):
        return g.copy(), {'reason':'zero_or_unqualified_native','attempted':False}
    side=0 if arm=='left' else 1
    base=paths(c); before=paths(g)
    gain=np.linalg.norm(base[-1,side]-p)-np.linalg.norm(before[-1,side]-p)
    if gain>=.0001:
        return g.copy(), {'reason':'endpoint_already_qualified','attempted':False,'original_endpoint_gain_m':float(gain)}
    result,info=refine(c,g,arm=arm,target=p,paths=paths)
    final=paths(result); gains=np.linalg.norm(base[:,side]-p,axis=1)-np.linalg.norm(final[:,side]-p,axis=1)
    return result,dict(info,attempted=True,original_endpoint_gain_m=float(gain),
        final_endpoint_gain_m=float(gains[-1]),minimum_prefix_gain_m=float(np.min(gains)),
        scope='bounded proposal; unchanged downstream guards decide authorization')
