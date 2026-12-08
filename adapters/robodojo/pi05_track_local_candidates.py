"""Current-source local part hypotheses for a pending visual track.

The previous point only ranks current parent hypotheses; it is never a target,
identity proof, receipt, or substitute for current depth and visual review.
"""
import numpy as np
from pi05_v15_marks import project_point, current_support
from pi05_depth_geometry import depth_target


def parent_candidates(frames, proposal, previous_point):
    prior=np.asarray(previous_point,dtype=float)
    if prior.shape!=(3,) or not np.isfinite(prior).all():raise ValueError('invalid prior point')
    candidates=[]
    for view,frame in frames.items():
        try:
            uv=project_point(frame,prior);x,y=np.rint(uv).astype(int)
            h,w=frame['depth_m'].shape
            if not (1<=x<w-1 and 1<=y<h-1):continue
            depth=depth_target(frame['depth_m'],uv,frame['intrinsic'],np.linalg.inv(frame['world_from_optical']))
            difference=float(np.linalg.norm(np.asarray(depth['world_xyz'])-prior))
            if difference>.02:continue
            for m in proposal['marks']:
                if m['view']==view and m['support_kind']=='object_silhouette' and m['mask'][y,x]:
                    candidates.append((difference,int(m['area']),view,str(m['mark_id'])))
        except (ValueError,IndexError,np.linalg.LinAlgError):continue
    return sorted(candidates)


def augment(frames,proposal,previous_point,*,proposer=None,binder=None):
    if proposer is None:
        from pi05_local_point_candidates_dev import propose as proposer
    if binder is None:
        from pi05_local_point_binding_dev import bind as binder
    parents=parent_candidates(frames,proposal,previous_point)
    receipt={'status':'empty','observation_ref':proposal['observation_ref'],'original_proposal_set_ref':proposal['proposal_set_ref'],'parent_candidates':len(parents),'scope':'previous point ranks current hypotheses only; no identity or action authorization'}
    if not parents:return proposal,receipt
    _,_,view,parent_id=parents[0]
    parent=next(m for m in proposal['marks'] if m['mark_id']==parent_id)
    rows,meta=proposer(frames[view],parent['mask'])
    supported=[]
    for row in rows:
        try:
            current_support(frames,{'view':view,'mask':row['mask']},np.asarray(row['raw_world_m']))
            supported.append(row)
        except ValueError:continue
    # The distance orders current measured hypotheses, never commits the old point.
    supported.sort(key=lambda r:float(np.linalg.norm(np.asarray(r['raw_world_m'])-np.asarray(previous_point))))
    if not supported:
        receipt.update(parent_id=parent_id,view=view,generated=len(rows),metadata=meta,reason='no_current_multiview_supported_local_points')
        return proposal,receipt
    revised,added=binder(proposal,frames,parent_id,supported[:12])
    receipt.update(status='ok',parent_id=parent_id,view=view,parent_mask_sha256=parent['mask_sha256'],generated=len(rows),supported=len(supported),added=[m['mark_id'] for m in added],proposal_set_ref=revised['proposal_set_ref'],metadata=meta)
    return revised,receipt
