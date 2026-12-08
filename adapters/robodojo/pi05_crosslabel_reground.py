"""Detect same-pixel cross-label hypotheses and validate a bounded re-ground."""
import math

def _name(c):
    return " ".join(str(c.get("label", "")).lower().split())

def _point(c):
    p=c.get("point_xy")
    if not isinstance(p,(list,tuple)) or len(p)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in p): return None
    return tuple(float(v) for v in p)

def conflicting_labels(candidates, hits):
    if len(hits)!=1 or not isinstance(candidates,list): return []
    hit=hits[0]; pt=_point(hit); target=_name(hit)
    if pt is None or not target: return []
    conflicts=[]
    for c in candidates:
        if not isinstance(c,dict) or c is hit or _point(c)!=pt: continue
        other=_name(c)
        if not other or other==target or other.endswith(" "+target) or target.endswith(" "+other): continue
        if other not in conflicts: conflicts.append(other)
    return conflicts

def retry_valid(candidates,hits,conflicts):
    if len(hits)!=1 or not conflicts or conflicting_labels(candidates,hits): return False
    point=_point(hits[0]);
    if point is None: return False
    for label in conflicts:
        matches=[_point(c) for c in candidates if isinstance(c,dict) and _name(c)==label]
        if not matches or any(p is None or p==point for p in matches): return False
    return True
