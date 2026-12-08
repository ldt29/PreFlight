"""Bounded fresh-observation retry after a model or waypoint abstention."""
class MissingSurfaceRetry:
    def __init__(self):
        self.pending = False
        self.used = False
    def consume(self, periodic):
        if periodic:
            self.pending = False
            self.used = False
            return False
        retry = self.pending and not self.used
        self.pending = False
        if retry:
            self.used = True
        return retry
    def observe(self, called, reason):
        if called and not self.used and reason in ("agent_waypoint_abstained", "model_abstained"):
            self.pending = True
