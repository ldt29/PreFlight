"""Compare two same-observation stereo hypotheses; agreement is not correctness."""
import numpy as np

def check(first,second,triangulate,*,max_separation_m=.015):
    result={"status":"unavailable","scope":"two model stereo hypotheses on one observation; not identity, correctness, collision or grasp proof"}
    if not isinstance(first,dict) or not isinstance(second,dict):return {**result,"reason":"missing_decision"}
    if first.get("target_id")!=second.get("target_id") or first.get("phase")!=second.get("phase") or str(first.get("label","")).strip().casefold()!=str(second.get("label","")).strip().casefold():return {**result,"reason":"identity_or_phase_conflict"}
    if first.get("mode")=="none" or second.get("mode")=="none":return {**result,"reason":"model_abstained"}
    if not np.isfinite(max_separation_m) or max_separation_m<=0:raise ValueError("invalid_threshold")
    try:
        xyz=[];gaps=[]
        for d in (first,second):
            points=[]
            for k in ("left_pixel","right_pixel"):
                a=np.asarray(d.get(k),dtype=float)
                if a.shape!=(2,) or not np.isfinite(a).all() or (a<0).any() or (a>=192).any():raise ValueError("invalid_stereo_pixel")
                points.append((a*256/192).tolist())
            g=triangulate(*points);v=np.asarray(g["xyz_base"],dtype=float)
            if v.shape!=(3,) or not np.isfinite(v).all():raise ValueError("invalid_geometry")
            gap=float(g["ray_gap_m"])
            if not np.isfinite(gap):raise ValueError("invalid_gap")
            xyz.append(v);gaps.append(gap)
        dist=float(np.linalg.norm(xyz[0]-xyz[1]))
        return {**result,"status":"agree" if dist<=max_separation_m else "conflict","reason":"within_threshold" if dist<=max_separation_m else "stereo_hypothesis_spread","separation_m":dist,"threshold_m":max_separation_m,"hypotheses_base_m":[v.tolist() for v in xyz],"ray_gaps_m":gaps}
    except (ValueError,TypeError,KeyError,IndexError):return {**result,"reason":"invalid_or_unavailable_stereo"}
