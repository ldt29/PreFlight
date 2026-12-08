"""Optionally initialize observation-only tracking when guidance is declined."""
import math
def seed_abstention(tracker,decision,review,obs,cameras,base,quat,ee,step,commanded_closed,width,hand_quat=None):
    out={"status":"unavailable","reason":"no_eligible_observation","scope":"observation-only hypothesis; not object identity, grasp or action guidance"}
    if tracker is None or tracker.state is not None or not isinstance(decision,dict):return out
    if decision.get("mode")!="none" or decision.get("target_id")!="grasp_object" or decision.get("phase") not in ("grasp","observe"):return out
    old=(review or {}).get("initial_decision") if isinstance(review,dict) else None
    for source,d in (("final",decision),("initial",old)):
        if not isinstance(d,dict) or d.get("target_id")!="grasp_object" or d.get("phase") not in ("grasp","observe") or d.get("label")!=decision.get("label"):continue
        c=d.get("confidence")
        if isinstance(c,bool) or not isinstance(c,(int,float)) or not math.isfinite(c) or c<.7:continue
        for side in ("left","right"):
            pixel=d.get(side+"_pixel")
            if not isinstance(pixel,(list,tuple)) or len(pixel)!=2:continue
            try:
                x,y=map(float,pixel)
                if not (math.isfinite(x) and math.isfinite(y) and 0<=x<192 and 0<=y<192):continue
                key=cameras[side]
                if tracker.seed(side,[x,y],obs[key],obs[key+"_depth"],base,quat,ee,step):
                    eligible = bool(commanded_closed and math.isfinite(float(width)) and float(width)>=.014)
                    tracker.state['was_eligible']=eligible
                    return {"status":"seeded","source":source,"camera":side,"pixel_192":[x,y],"closed_anchor_eligible":eligible,"scope":out["scope"]}
            except (KeyError,TypeError,ValueError):continue
    # Wrist-only reseeding supplies the *current* hand orientation to the
    # moving-camera RGB-D projection. It remains observation-only.
    d=decision; pixel=d.get("wrist_pixel"); c=d.get("confidence")
    if hand_quat is not None and not isinstance(c,bool) and isinstance(c,(int,float)) and math.isfinite(c) and c>=.7 and isinstance(pixel,(list,tuple)) and len(pixel)==2:
        try:
            x,y=map(float,pixel); key=cameras["wrist"]
            if all(math.isfinite(v) and 0<=v<192 for v in (x,y)) and tracker.seed("wrist",[x,y],obs[key],obs[key+"_depth"],base,quat,ee,step,hand_quat=hand_quat):
                eligible=bool(commanded_closed and math.isfinite(float(width)) and float(width)>=.014)
                tracker.state["was_eligible"]=eligible
                return {"status":"seeded","source":"final","camera":"wrist","pixel_192":[x,y],"closed_anchor_eligible":eligible,"scope":out["scope"]}
        except (KeyError,TypeError,ValueError):pass
    return out
