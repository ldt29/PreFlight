"""Propose, never confirm, a temporally close same-class observation."""
import re

def propose_alternative(diagnostic, candidates, selected, role_class, max_distance=.04, min_margin=.03, jump=.06):
    if not isinstance(role_class, str) or not role_class:
        return None
    entries = diagnostic.get("candidates", [])
    chosen = [x for x in entries if x.get("index") == selected]
    if len(chosen) != 1 or chosen[0].get("distance_to_previous_m") is None or chosen[0]["distance_to_previous_m"] <= jump:
        return None
    possible = []
    for entry in entries:
        i=entry.get("index"); d=entry.get("distance_to_previous_m")
        if type(i) is not int or not (0 <= i < len(candidates)) or i == selected or d is None:
            continue
        label=str(candidates[i].get("label", "")).lower()
        if re.search(r"(?<!\w)" + re.escape(role_class) + r"(?!\w)",label):
            possible.append((float(d), i))
    possible.sort()
    if not possible or possible[0][0] > max_distance:
        return None
    if len(possible) > 1 and possible[1][0]-possible[0][0] < min_margin:
        return None
    return {"index":possible[0][1], "distance_m":possible[0][0], "selected_jump_m":chosen[0]["distance_to_previous_m"], "scope":"unverified proposal; visual identity and task role checks required"}
