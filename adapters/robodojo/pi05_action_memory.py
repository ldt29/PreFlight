"""Compact commanded-action record; observation remains separate from execution."""
import numpy as np

def summarize_command(candidate, selected, state):
    c=np.asarray(candidate,dtype=float); s=np.asarray(selected,dtype=float); q=np.asarray(state,dtype=float)
    if c.ndim!=2 or c.shape!=s.shape or c.shape[1]!=14 or c.shape[0]<1 or q.shape!=(14,):
        raise ValueError("unexpected action or state shape")
    if not all(np.isfinite(x).all() for x in (c,s,q)):
        raise ValueError("nonfinite action or state")
    return {"scope":"joint targets issued to environment, not proof of execution or object motion",
            "action_space":"absolute joint targets", "horizon":int(len(s)),
            "state_before":q.tolist(), "candidate_first":c[0].tolist(), "candidate_last":c[-1].tolist(),
            "selected_first":s[0].tolist(), "selected_last":s[-1].tolist(),
            "max_abs_selected_minus_candidate":float(np.max(np.abs(s-c)))}


def compare_observation_to_command(state, previous):
    """Compare the next observed policy state with the last issued target."""
    if not previous or not isinstance(previous.get("command"),dict):return None
    q=np.asarray(state,dtype=float); target=np.asarray(previous["command"].get("selected_last"),dtype=float)
    if q.shape!=(14,) or target.shape!=(14,) or not np.isfinite(q).all() or not np.isfinite(target).all():
        raise ValueError("invalid observed joint state or previous target")
    delta=q-target
    return {"observed_state":q.tolist(),"observed_minus_final_command":delta.tolist(),
            "scope":"current observed joint state vs last issued target; does not prove all targets executed or object motion"}
