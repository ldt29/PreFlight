"""Validate target roles without rejecting observation-only abstentions."""

def validate_phase_target(decision):
    phase = decision.get("phase")
    target = decision.get("target_id")
    mode = decision.get("mode")
    if phase not in ("observe", "grasp", "place", "interact", "recover"):
        raise ValueError("invalid phase")
    if target not in ("grasp_object", "place_target", "interaction_target"):
        raise ValueError("invalid target identity")
    # An abstaining observer may name the target it is trying to see.  No
    # actionable command gets the relaxed phase/target contract.
    if mode == "none" and phase in ("observe", "recover"):
        return
    if (phase == "place") != (target == "place_target") or (phase == "interact") != (target == "interaction_target"):
        raise ValueError("phase and target mismatch")
