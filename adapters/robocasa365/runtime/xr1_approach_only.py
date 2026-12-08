"""Task-agnostic first-approach handoff from public geometry; not contact proof."""
import numpy as np
from scipy.spatial.transform import Rotation

STANDOFF_M = .15
GAIN = .05 * .22019056029085984


def path_clearance(start, points, target):
    """Minimum distance along every segment, including the initial position."""
    vertices = np.vstack([start, points])
    a, b = vertices[:-1], vertices[1:]
    delta = b-a
    denom = np.sum(delta*delta, axis=1)
    t = np.divide(np.sum((target-a)*delta, axis=1), denom,
                  out=np.zeros_like(denom), where=denom>0)
    closest = a + np.clip(t, 0, 1)[:, None]*delta
    return float(np.min(np.linalg.norm(closest-target, axis=1)))


class ApproachOnly:
    def __init__(self):
        self.stopped = None
        self.target_world = None
        self.target_role = None

    def assess(self, ee, base, quat, candidate, *, closed=False, holding=False,
               phase=None, context=None, decision=None):
        """Latch once near the first target; never resume for another stage."""
        row = {'standoff_m': STANDOFF_M, 'scope': 'public geometric approach proxy; no contact/IK/collision certification'}
        try:
            x, origin, q, act = [np.asarray(v, float) for v in (ee, base, quat, candidate)]
            if x.shape!=(3,) or origin.shape!=(3,) or q.shape!=(4,) or act.shape!=(16,12) or not all(np.isfinite(v).all() for v in (x,origin,q,act)):
                raise ValueError('invalid_public_geometry')
            rot = Rotation.from_quat(q)
            intent = decision or {}
            if closed or holding or np.any(act[:,6]>=.5) or phase=='place' or intent.get('phase')=='place':
                self.stopped = self.stopped or 'closure_holding_or_place_observed'
            entry = (context or {}).get('entry') or {}
            if entry:
                target = np.asarray(entry.get('center'),float)
                if target.shape!=(3,) or not np.isfinite(target).all():raise ValueError('invalid_surface')
                role = entry.get('id')
                if self.target_role is not None and role!=self.target_role:
                    self.stopped = self.stopped or 'first_target_role_changed'
                self.target_role = role
                self.target_world = origin + rot.apply(target)
            if self.target_world is None:
                row.update(allowed=False, reason=self.stopped or 'no_observed_first_target')
                return row
            target = rot.inv().apply(self.target_world-origin)
            path = x + np.cumsum(np.clip(act[:,:3],-1,1),axis=0)*GAIN
            distance = float(np.linalg.norm(x-target))
            clearance = path_clearance(x,path,target)
            row.update(target_base_m=target.tolist(), observed_distance_m=distance,
                       native_nominal_min_distance_m=clearance)
            if distance<=STANDOFF_M:
                self.stopped = self.stopped or 'observed_standoff_reached'
            elif clearance<=STANDOFF_M:
                self.stopped = self.stopped or 'native_candidate_enters_precontact_standoff'
            # Guidance is only for approach, with observable nominal progress.
            progress = distance-float(np.linalg.norm(path[-1]-target))
            row['native_nominal_progress_m'] = progress
            row.update(allowed=self.stopped is None and progress>0,
                       reason=self.stopped or ('approaching_outside_standoff' if progress>0 else 'candidate_not_approaching'))
            return row
        except (ValueError,TypeError,KeyError):
            row.update(allowed=False,reason=self.stopped or 'invalid_public_geometry')
            return row


def proposal_clear(context, ee, gate):
    if not gate.get('allowed'):return False
    try:
        points=np.asarray(context['proposal']['waypoints'],float)
        x=np.asarray(ee,float);target=np.asarray(gate['target_base_m'],float)
        return bool(points.ndim==2 and points.shape[1:]==(3,) and np.isfinite(points).all()
                    and path_clearance(x,points,target)>STANDOFF_M)
    except (ValueError,TypeError,KeyError):return False


def selected_clear(actions, ee, gate, prefix=4):
    try:
        x=np.asarray(ee,float);a=np.asarray(actions,float)
        target=np.asarray(gate['target_base_m'],float)
        return bool(gate.get('allowed') and a.shape==(16,12) and np.isfinite(a).all()
                    and path_clearance(x,x+np.cumsum(np.clip(a[:prefix,:3],-1,1),axis=0)*GAIN,target)>STANDOFF_M)
    except (ValueError,TypeError,KeyError):return False
