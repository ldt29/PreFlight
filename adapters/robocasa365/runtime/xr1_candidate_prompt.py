"""Compact candidate presentation; never modifies policy or geometry arrays."""
import numpy as np

def prompt_candidate(candidate):
    value=np.asarray(candidate,dtype=float)
    if value.shape!=(16,12) or not np.isfinite(value).all():raise ValueError('invalid candidate')
    return np.round(value,4).tolist()
