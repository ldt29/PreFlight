"""Public-observation contract for agent-generated AGP motion requests.

No simulator object state, evaluator result or inferred grasp is accepted. This
module validates input only; it does not plan, validate collisions, or execute.
"""
from dataclasses import dataclass
import math
import numpy as np

@dataclass(frozen=True)
class PublicRequest:
    observation_id: str
    state: np.ndarray
    bases: dict
    arm: str
    delta_base_m: np.ndarray
    fingers_m: dict
    held: dict
    evidence: dict


def rigid(m):
    a=np.asarray(m,dtype=float)
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1],atol=1e-6):
        raise ValueError('invalid public robot base')
    r=a[:3,:3]
    if not np.allclose(r.T@r,np.eye(3),atol=1e-5) or not np.isclose(np.linalg.det(r),1,atol=1e-5):
        raise ValueError('base rotation must be rigid')
    return a.copy()


def prepare_request(*,observation_id,state,bases,decision,fingers_m,held,evidence):
    """Convert an approved visible-agent delta to a public AGP command request.

    `held` must be backed by visible evidence in the caller; an unknown value is
    rejected. Finger geometry must come from public measured joints or a
    deliberately conservative bound, never from an action command.
    """
    if not isinstance(observation_id,str) or not observation_id or len(observation_id)>200:
        raise ValueError('invalid observation id')
    q=np.asarray(state,dtype=float)
    if q.shape!=(14,) or not np.isfinite(q).all():raise ValueError('invalid current public state')
    if not isinstance(bases,dict) or set(bases)!={'left','right'}:raise ValueError('two bases required')
    b={a:rigid(bases[a]) for a in ('left','right')}
    if not isinstance(decision,dict) or decision.get('intervene') is not True:
        raise ValueError('agent did not approve intervention')
    arm=decision.get('arm')
    if arm not in ('left','right'):raise ValueError('invalid target arm')
    delta=np.asarray(decision.get('tcp_delta_base_m'),dtype=float)
    if delta.shape!=(3,) or not np.isfinite(delta).all() or not .001<=np.linalg.norm(delta)<=.06:
        raise ValueError('invalid agent delta in arm base metres')
    if not isinstance(held,dict) or set(held)!={'left','right'} or any(type(held[a]) is not bool for a in held):
        raise ValueError('observed held state required for both arms')
    if not isinstance(evidence,dict) or set(evidence)!={'left','right'} or any(not isinstance(evidence[a],str) or not evidence[a].strip() for a in evidence):
        raise ValueError('held-state evidence required for both arms')
    if not isinstance(fingers_m,dict) or set(fingers_m)!={'left','right'}:
        raise ValueError('two finger geometry values required')
    finger={}
    for a in ('left','right'):
        v=fingers_m[a]
        if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or not 0<=v<=.044:
            raise ValueError('invalid finger position in metres')
        finger[a]=float(v)
    return PublicRequest(observation_id,q.copy(),b,arm,delta.copy(),finger,dict(held),dict(evidence))


def native_actions(req):
    if not isinstance(req,PublicRequest):raise ValueError('validated request required')
    return {req.arm:{'command':'move_delta','args':{'dpos':req.delta_base_m.tolist(),'speed_profile':'precision'}}}
