"""v1 mechanical cost-scale calibration, never tuned on episode success.

Probe002 used mean path weight4/16 and left the0.1 normalized bound largely
unused (example5cm request ->4.4mm nominal endpoint). Retain the existing4.0
metric cost coefficient per path position; the unchanged bounded sampler
selects feasible strength. This changes no model prompt, offset or action bound.
"""
GOAL_WEIGHT = 4.0
