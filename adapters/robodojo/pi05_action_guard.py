"""Admission check for offline Pi0.5 action alternatives (not a collision test)."""
import numpy as np

def select_action(candidate, guided, *, arm, limits, max_joint_delta_rad):
    """Admit only finite bounded changes to one arm, otherwise preserve candidate.

    Inputs are decoded physical targets [horizon,14], already in official
    [left six, left gripper, right six, right gripper] order. Limits [6,2] are
    for the selected arm. This does not establish collision/contact safety.
    """
    c=np.asarray(candidate);g=np.asarray(guided);bounds=np.asarray(limits,dtype=float)
    if c.ndim!=2 or c.shape[-1]!=14 or g.shape!=c.shape or arm not in ('left','right'):
        raise ValueError('invalid action shape or arm')
    if not np.isfinite(c).all():raise ValueError('candidate is nonfinite')
    if bounds.shape!=(6,2) or not np.isfinite(bounds).all() or np.any(bounds[:,0]>=bounds[:,1]):raise ValueError('invalid limits')
    if not np.isfinite(max_joint_delta_rad) or max_joint_delta_rad<=0:raise ValueError('invalid bound')
    reason=None;start=0 if arm=='left' else 7;idx=np.arange(start,start+6);other=np.ones(14,dtype=bool);other[idx]=False
    if not np.isfinite(g).all():reason='nonfinite_guidance'
    elif not np.array_equal(c[:,other],g[:,other]):reason='unselected_dimensions_changed'
    elif np.any(np.abs(g[:,idx]-c[:,idx])>max_joint_delta_rad):reason='correction_exceeds_bound'
    elif np.any(g[:,idx]<bounds[:,0]) or np.any(g[:,idx]>bounds[:,1]):reason='joint_limit'
    if reason:return c.copy(),{'accepted':False,'reason':reason}
    return g.copy(),{'accepted':True,'reason':'bounded_joint_change'}
