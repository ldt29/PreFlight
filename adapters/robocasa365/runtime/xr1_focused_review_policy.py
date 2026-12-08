"""Decide whether an immediate second visual review has an initial lead."""
import math

def review_needed(decision):
 if not isinstance(decision,dict):return True
 confidence=decision.get('confidence')
 known_low=(type(confidence) in (int,float) and math.isfinite(confidence) and 0<=confidence<.2)
 no_pixels=all(k in decision and decision[k] is None for k in ('left_pixel','right_pixel','wrist_pixel'))
 return not (decision.get('mode')=='none' and known_low and no_pixels)
