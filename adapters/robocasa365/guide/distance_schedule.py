"""DEV guidance envelope from observed EE-to-target distance in meters."""
import math

def distance_factor(distance):
    distance=float(distance)
    if not math.isfinite(distance) or distance < 0: raise ValueError('invalid distance')
    return max(0.,min(1.,(distance-.05)/.20))
