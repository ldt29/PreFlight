"""Bound-aware public FK refinement; final guards remain authoritative."""
import numpy as np
from pi05_v14_bounds import bound
from pi05_vertical_projection_dev import project
from pi05_candidate_feasibility_dev import no_vertical_deterioration


def refine(native, proposed, *, arm, target, paths):
    c=np.asarray(native,float);g=np.asarray(proposed,float);p=np.asarray(target,float)
    if c.shape!=g.shape or c.ndim!=2 or c.shape[1]!=14 or not len(c) or arm not in ('left','right') or p.shape!=(3,) or not all(np.isfinite(x).all() for x in (c,g,p)):
        raise ValueError('finite native/proposed paths required')
    if np.array_equal(c,g):return c.copy(),{'reason':'zero_exact','accepted_iterations':0}
    side=0 if arm=='left' else 1;start=0 if arm=='left' else 7
    baseline=paths(c);base_distance=np.linalg.norm(baseline[:,side]-p,axis=1);best=g.copy();best_gain=float(np.min(base_distance-np.linalg.norm(paths(best)[:,side]-p,axis=1)));accepted=0;eps=1e-4
    for _ in range(4):
        q=paths(best);dist=np.linalg.norm(q[:,side]-p,axis=1);grad=np.empty((len(c),6))
        for j in range(6):
            x=best.copy();x[:,start+j]+=eps
            grad[:,j]=(np.linalg.norm(paths(x)[:,side]-p,axis=1)-dist)/eps
        norm=np.linalg.norm(grad,axis=1);step=np.divide(grad,norm[:,None],out=np.zeros_like(grad),where=norm[:,None]>1e-10)
        proposal=best.copy();proposal[:,start:start+6]=np.clip(best[:,start:start+6]-.0015*step,c[:,start:start+6]-.01,c[:,start:start+6]+.01)
        proposal,_=project(c,proposal,arm=arm,target=p,paths=paths);proposal,_=bound(c,proposal,arm=arm,paths=paths)
        candidate=paths(proposal);z_ok,_=no_vertical_deterioration(baseline,candidate,p,arm);gain=float(np.min(base_distance-np.linalg.norm(candidate[:,side]-p,axis=1)))
        if not z_ok or gain<=best_gain+1e-8:break
        best=proposal;best_gain=gain;accepted+=1
    return best,{'reason':'bounded_prefix_refinement','accepted_iterations':accepted,'minimum_prefix_improvement_m':best_gain,
        'scope':'proposal only, unchanged native bounds and all guards remain authoritative'}
