"""One fresh-observation retry per periodic interval after stereo mismatch."""
class RelocalizeRetry:
    def __init__(self):
        self.pending = False
        self.used = False
    def consume(self, periodic):
        if periodic:
            self.used = False
            self.pending = False
            return False
        retry = self.pending and not self.used
        self.pending = False
        if retry:
            self.used = True
        return retry
    def observe(self, called, error):
        if called and error and "stereo mismatch" in error and not self.used:
            self.pending = True
