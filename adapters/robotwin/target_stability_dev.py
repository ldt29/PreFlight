"""DEV-only target gate; all inputs are public grounder outputs."""
import re
import numpy as np

STOP = frozenset("a an the with of on in and to top bottom left right small large gray grey red blue green black white silver".split())

def words(label):
    return set(re.findall(r"[a-z0-9]+", str(label).lower())) - STOP

class TargetGate:
    def __init__(self, jump_m=0.10, reacquire_m=0.04):
        self.jump_m, self.reacquire_m = jump_m, reacquire_m
        self.previous = None
        self.pending = None

    def check(self, target, views):
        result = {'jump_threshold_m': self.jump_m, 'reacquire_threshold_m': self.reacquire_m}
        if target is None:
            self.pending = None
            return None, dict(result, reason='no_head_target')
        p = np.asarray(target, dtype=float)
        if p.shape != (3,) or not np.isfinite(p).all():
            self.pending = None
            return None, dict(result, reason='invalid_target')
        head = next((v for v in views if v.get('camera') == 'head'), {})
        h = words(head.get('label', ''))
        conflicts = [v['camera'] for v in views if v.get('camera') in ('left_wrist', 'right_wrist')
                     and words(v.get('label', '')) and h and not (words(v['label']) & h)]
        result['conflicting_views'] = conflicts
        result['head_label'] = head.get('label')
        if conflicts:
            self.pending = None
            return None, dict(result, reason='cross_view_label_disagreement')
        jump = None if self.previous is None else float(np.linalg.norm(p-self.previous))
        result['jump_m'] = jump
        if jump is not None and jump > self.jump_m:
            pending_distance = None if self.pending is None else float(np.linalg.norm(p-self.pending))
            result['pending_distance_m'] = pending_distance
            if pending_distance is None or pending_distance > self.reacquire_m:
                self.pending = p.copy()
                return None, dict(result, reason='large_jump_reacquire')
            result['reacquired'] = True
        self.previous = p.copy()
        self.pending = None
        return p, dict(result, reason='accepted')
