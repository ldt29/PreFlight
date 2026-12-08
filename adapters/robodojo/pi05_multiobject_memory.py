"""Observation-grounded multi-object hypotheses; no simulator state or control."""
import re

def shares_destination_class(label, destination):
    """Conservative lexical ambiguity trigger, never an identity decision.

    A plural detector noun must not bypass the singular same-class guard and
    turn a source collection into one tracked object. Independent visual
    binding remains necessary; this does not singularize an accepted label.
    """
    if not isinstance(label, str) or not isinstance(destination, str):
        return False
    source = re.findall(r"[a-z0-9]+", label.lower())
    target = re.findall(r"[a-z0-9]+", destination.lower())
    if not source or not target:
        return False
    head = target[-1]
    return source[-1] in {head, head + 's', head + 'es'}

def _label(value):
    if not isinstance(value, str):
        raise ValueError("invalid label")
    value = " ".join(value.strip().lower().split())
    if not value or len(value) > 80 or not re.fullmatch(r"[a-z0-9][a-z0-9 _-]*", value):
        raise ValueError("invalid label")
    return value

class MultiObjectMemory:
    """Track unique semantic object hypotheses, never infer success from commands.

    A name is a provisional hypothesis. Duplicate objects of a name are
    deliberately unsupported until there is a reliable association mechanism.
    """
    def __init__(self):
        self.active = None
        self.completed = {}
        self.last_frame = None
        self.held_seen = False
        self.abandoned = {}
        self.missing_count = 0
        self.missing_last_frame = None
        self.deferred = {}
        self.inside_unheld_count = 0
        self.unverified_count = 0
        self.unverified_last_frame = None

    def select(self, label, *, image_hash, matching_candidates, revisit_deferred=False, revisit_abandoned=False):
        label = _label(label)
        if not isinstance(image_hash, str) or re.fullmatch(r"[0-9a-f]{64}", image_hash) is None:
            return {"status": "rejected", "reason": "invalid_image_hash"}
        if self.active is not None:
            return {"status": "rejected", "reason": "active_object_unresolved"}
        if label in self.deferred and revisit_deferred is not True:
            return {"status": "rejected", "reason": "deferred_needs_revisit"}
        if label in self.abandoned and revisit_abandoned is not True:
            return {"status": "rejected", "reason": "previously_unresolved"}
        if revisit_abandoned is True:
            if label not in self.abandoned or revisit_deferred is True:
                return {"status": "rejected", "reason": "not_abandoned_or_conflicting_revisit"}
            if self.abandoned[label].get("image_hash") == image_hash:
                return {"status": "rejected", "reason": "revisit_requires_fresh_image"}
        if label in self.completed:
            return {"status": "rejected", "reason": "completed_name_identity_ambiguous"}
        if type(matching_candidates) is not int or matching_candidates != 1:
            return {"status": "rejected", "reason": "candidate_not_unique"}
        if revisit_deferred is True and label not in self.deferred:
            return {"status": "rejected", "reason": "not_deferred"}
        if revisit_deferred is True:
            del self.deferred[label]
        if revisit_abandoned is True:
            del self.abandoned[label]
        self.target_verified()
        self.active = label
        self.last_frame = image_hash
        self.held_seen = False
        self.inside_unheld_count = 0
        return {"status": "selected_hypothesis", "label": label, "image_hash": image_hash}

    def observe(self, *, label, image_hash, identity_consistent, visibly_held,
                inside_destination, gripper_separated, stationary):
        label = _label(label)
        if self.active != label:
            return {"status": "unavailable", "reason": "not_active_object"}
        if not isinstance(image_hash, str) or re.fullmatch(r"[0-9a-f]{64}", image_hash) is None or image_hash == self.last_frame:
            return {"status": "unavailable", "reason": "missing_or_repeated_image"}
        evidence = (identity_consistent, visibly_held, inside_destination, gripper_separated, stationary)
        if any(x is not None and type(x) is not bool for x in evidence):
            raise ValueError("invalid visual evidence")
        self.last_frame = image_hash
        if identity_consistent is not True:
            self.held_seen = False
            self.inside_unheld_count = 0
            return {"status": "unavailable", "reason": "identity_not_verified"}
        # Independent frames can justify deferring a likely in-container object,
        # but not its completion, orientation, or a grasp we never observed.
        if (not self.held_seen and visibly_held is False and inside_destination is True
                and gripper_separated is True):
            self.inside_unheld_count += 1
            if self.inside_unheld_count >= 3:
                old = self.active
                self.deferred[old] = {"reason": "three_distinct_inside_unheld_hypotheses", "image_hash": image_hash,
                                      "scope": "unresolved; must recheck identity, orientation and placement"}
                self.active = None
                self.inside_unheld_count = 0
                return {"status": "deferred_unverified", "label": old}
        else:
            self.inside_unheld_count = 0
        if visibly_held is True:
            self.held_seen = True
            return {"status": "held_hypothesis", "label": label}
        if self.held_seen and inside_destination is True and gripper_separated is True and stationary is True:
            self.completed[label] = {"image_hash": image_hash, "scope": "visual hypothesis, not task success or orientation verification"}
            self.active = None
            self.held_seen = False
            return {"status": "placed_hypothesis", "label": label}
        if self.held_seen and visibly_held is False and inside_destination is False:
            self.held_seen = False
            return {"status": "reobserve", "reason": "possible_drop"}
        return {"status": "unresolved", "label": label}

    def target_missing(self, image_hash):
        if self.active is None or self.held_seen:
            return {"status": "unavailable", "reason": "no_releasable_target"}
        if not isinstance(image_hash, str) or re.fullmatch(r"[0-9a-f]{64}", image_hash) is None or image_hash == self.missing_last_frame:
            return {"status": "unavailable", "reason": "missing_or_repeated_image"}
        self.missing_last_frame = image_hash
        self.missing_count += 1
        if self.missing_count < 3:
            return {"status": "reobserve", "missing_count": self.missing_count}
        old = self.active
        self.abandoned[old] = {"reason": "three_distinct_unresolved_observations", "image_hash": image_hash}
        self.active = None
        self.missing_count = 0
        self.missing_last_frame = None
        return {"status": "released_unresolved", "label": old}

    def target_unverified(self, image_hash):
        """Release a source as unresolved after repeated distinct failed point reviews."""
        if self.active is None or self.held_seen:
            return {"status": "unavailable", "reason": "no_releasable_target"}
        if not isinstance(image_hash, str) or re.fullmatch(r"[0-9a-f]{64}", image_hash) is None or image_hash == self.unverified_last_frame:
            return {"status": "unavailable", "reason": "invalid_or_repeated_image"}
        self.unverified_last_frame = image_hash
        self.unverified_count += 1
        if self.unverified_count < 3:
            return {"status": "reobserve", "unverified_count": self.unverified_count}
        old = self.active
        self.abandoned[old] = {"reason": "three_distinct_point_reviews_unverified", "image_hash": image_hash,
                               "scope": "unresolved target hypothesis; not completion or absence"}
        self.active = None
        self.unverified_count = 0
        self.unverified_last_frame = None
        return {"status": "released_unresolved", "label": old}

    def review_target_point(self, *, valid, point_on_target, image_hash):
        """Unknown or invalid review interrupts a run of explicit negative reviews."""
        if valid is not True or point_on_target is not False:
            self.target_verified()
            return {"status": "unavailable", "reason": "review_not_explicitly_negative"}
        return self.target_unverified(image_hash)

    def target_verified(self):
        self.unverified_count = 0
        self.unverified_last_frame = None

    def target_seen(self):
        self.missing_count = 0
        self.missing_last_frame = None

    def snapshot(self):
        return {"active": self.active, "held_seen": self.held_seen,
                "completed": dict(self.completed), "abandoned": dict(self.abandoned), "deferred": dict(self.deferred),
                "scope": "observation hypotheses only; no identity, success or orientation guarantee"}

def choose_unique_source(candidates, destination, completed):
    """Accept only a uniquely tool-selected, concrete semantic label."""
    if not isinstance(candidates, list) or not isinstance(completed, dict):
        return None
    try:
        destination = _label(destination)
    except ValueError:
        return None
    selected = []
    for candidate in candidates:
        if not isinstance(candidate, dict) or candidate.get("is_target") is not True:
            continue
        try:
            label = _label(candidate.get("label"))
        except ValueError:
            continue
        words = set(re.findall(r"[a-z0-9]+", label))
        robot_parts = {"robot", "robotic", "arm", "gripper", "grasping", "finger", "fingers", "wrist", "effector", "hand"}
        # A role-qualified destination such as "destination box" is often
        # returned by the detector simply as "box". Treat a shared destination
        # head noun as ambiguous, not as a confirmed movable source.
        destination_words = re.findall(r"[a-z0-9]+", destination)
        destination_head = destination_words[-1] if destination_words else None
        if (label in (destination, "object", "source object", "item", "thing")
                or label in completed or words & robot_parts
                or (destination_head is not None and destination_head in words)
                or shares_destination_class(label, destination)):
            continue
        selected.append(label)
    return selected[0] if len(selected) == 1 else None
