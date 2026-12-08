"""Reframe a static AGP replay using a shared observed robot-base transform."""
import numpy as np


def reframe_shared(guide, old_bases, current_bases, atol=1e-5, alignment_tolerance=3e-4):
    transforms=[]
    for arm in ('left','right'):
        old=np.asarray(old_bases[arm],dtype=float);new=np.asarray(current_bases[arm],dtype=float)
        for m in (old,new):
            if m.shape != (4,4) or not np.isfinite(m).all() or not np.allclose(m[3],[0,0,0,1],atol=atol):
                raise ValueError('invalid base transform')
            r=m[:3,:3]
            if not np.allclose(r.T@r,np.eye(3),atol=atol) or not np.isclose(np.linalg.det(r),1,atol=atol):
                raise ValueError('nonrigid base transform')
        transforms.append(new@np.linalg.inv(old))
    if not np.isfinite(alignment_tolerance) or not 0 < alignment_tolerance <= 3e-4:
        raise ValueError('invalid alignment tolerance')
    if not np.allclose(transforms[0],transforms[1],rtol=0,atol=alignment_tolerance):
        raise ValueError('bases do not share one rigid frame change; max matrix delta %.6g' % np.max(np.abs(transforms[0]-transforms[1])))
    result={}
    for arm in ('left','right'):
        frames=np.asarray(guide['arms'][arm]['tcp_world'],dtype=float)
        if frames.ndim!=3 or frames.shape[1:]!=(4,4) or not np.isfinite(frames).all():
            raise ValueError('invalid guide transforms')
        result[arm]=(transforms[0 if arm == 'left' else 1]@frames).tolist()
    return result,{'left':transforms[0].tolist(),'right':transforms[1].tolist(),
                   'max_matrix_disagreement':float(np.max(np.abs(transforms[0]-transforms[1])))}
