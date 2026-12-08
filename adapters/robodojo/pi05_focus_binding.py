"""Propose a local same-class focus candidate, never certify object identity."""
import numpy as np

def proposal(candidates, previous_xy, class_label, radius_px=30., margin_px=10.):
    p=np.asarray(previous_xy,dtype=float)
    if p.shape!=(2,) or not np.isfinite(p).all() or not isinstance(candidates,list):return None
    matches=[]
    for i,c in enumerate(candidates):
        if not isinstance(c,dict):continue
        # Detectors may prefix the class with a role (e.g. source bowl).
        # This only admits a proximity hypothesis, never certifies identity.
        label_words=str(c.get("label","")).strip().lower().split()
        if not label_words or label_words[-1]!=str(class_label).strip().lower():continue
        try:q=np.asarray(c.get("point_xy"),dtype=float)
        except (ValueError,TypeError):continue
        if q.shape!=(2,) or not np.isfinite(q).all():continue
        matches.append((float(np.linalg.norm(q-p)),i))
    matches.sort()
    if not matches or matches[0][0]>radius_px:return None
    if len(matches)>1 and matches[1][0]-matches[0][0]<margin_px:return None
    return {"index":matches[0][1],"distance_px":matches[0][0],"scope":"proximity proposal; identity not established"}


def identity_fallback(hits, verify):
    """Verify the unique current role candidate when pixel association fails."""
    if not isinstance(hits, list) or len(hits) != 1:
        return {"accepted": False, "reason": "nonunique_current_candidate"}
    try:
        result = verify(hits[0])
    except Exception as exc:
        return {"accepted": False, "reason": "identity_check_error", "error": type(exc).__name__}
    if not isinstance(result, dict) or result.get("same_object") is not True:
        return {"accepted": False, "reason": "identity_unconfirmed", "identity": result}
    return {"accepted": True, "reason": "identity_hypothesis_verified", "identity": result,
            "scope": "visual identity hypothesis only; later geometry and action gates still apply"}
