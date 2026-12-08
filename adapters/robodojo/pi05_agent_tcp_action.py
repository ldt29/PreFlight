"""Convert observation-bound AGP-style TCP delta to world, without executing it."""
import numpy as np

def target(delta_base, tcp_base, world_from_base, max_delta_m=.06):
    d=np.asarray(delta_base,dtype=float);p=np.asarray(tcp_base,dtype=float);t=np.asarray(world_from_base,dtype=float)
    if d.shape!=(3,) or p.shape!=(3,) or t.shape!=(4,4) or not all(np.isfinite(x).all() for x in (d,p,t)):
        raise ValueError("invalid_tcp_action")
    if not np.allclose(t[3],[0,0,0,1],atol=1e-6) or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-4):
        raise ValueError("invalid_base_transform")
    distance=float(np.linalg.norm(d))
    if not .001 <= distance <= max_delta_m:
        raise ValueError("tcp_delta_outside_bounds")
    world=t@np.r_[p+d,1.]
    return {"tcp_goal_world_m":world[:3].tolist(),"tcp_delta_base_m":d.tolist(),"tcp_start_base_m":p.tolist(),"delta_norm_m":distance,"scope":"agent suggestion; no contact, reachability, collision or execution confirmation"}
