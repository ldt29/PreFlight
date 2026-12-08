"""Project a stalled-native correction toward non-deteriorating public FK Z.

Only proposes a correction; unchanged bounds and execution checks remain
mandatory. Reject/fallback when finite-difference projection cannot satisfy them.
"""
import numpy as np


def project(native, guided, *, arm, target, paths):
    c=np.asarray(native,float);g=np.asarray(guided,float);p=np.asarray(target,float)
    if c.shape!=g.shape or c.ndim!=2 or c.shape[1]!=14 or not len(c) or arm not in ('left','right') or p.shape!=(3,) or not all(np.isfinite(x).all() for x in (c,g,p)):
        raise ValueError('finite native and guided prefix required')
    side=0 if arm=='left' else 1;start=0 if arm=='left' else 7
    base=paths(c)[:,side,2]; baseline=np.abs(base-p[2]);result=g.copy();eps=1e-4
    iterations=0
    for iterations in range(8):
        z=paths(result)[:,side,2];error=np.abs(z-p[2])-baseline
        active=error>1e-9
        if not active.any():break
        jac=np.empty((len(c),6))
        for j in range(6):
            x=result.copy();x[:,start+j]+=eps
            jac[:,j]=(paths(x)[:,side,2]-z)/eps
        grad=jac*np.sign(z-p[2])[:,None];norm=np.sum(grad*grad,axis=1)
        good=active & (norm>1e-12)
        if not good.any():break
        correction=np.zeros_like(grad);correction[good]=(error[good]/norm[good])[:,None]*grad[good]
        result[:,start:start+6]-=correction
        result[:,start:start+6]=np.clip(result[:,start:start+6],c[:,start:start+6]-.01,c[:,start:start+6]+.01)
    residual=np.abs(paths(result)[:,side,2]-p[2])-baseline
    return result,{'iterations':iterations+1,'max_vertical_deterioration_m':float(np.max(residual)),
        'scope':'public FK projection proposal only; joint/slew/TCP, strict vertical, action and planner guards remain authoritative'}
