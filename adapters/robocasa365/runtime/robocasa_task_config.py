"""Explicit RoboCasa task selection, independent of the agent implementation."""
import re

def validate_config(task, seed, layout, style):
    if not isinstance(task, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,79}", task):
        raise ValueError("invalid_robocasa_task")
    for name, value in (("seed", seed), ("layout", layout), ("style", style)):
        if type(value) is not int or value < 0:
            raise ValueError("invalid_" + name)
