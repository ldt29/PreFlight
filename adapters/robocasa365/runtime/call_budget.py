"""Append-only, cross-process cap on planner invocation attempts."""
from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import time

class CallLimitReached(Exception):
    pass

def initialize_ledger(path, limit):
    if type(limit) is not int or limit < 0: raise ValueError('invalid limit')
    path = Path(path)
    with path.open('x', encoding='utf-8') as ledger:
        ledger.write(json.dumps({'version': 1, 'limit': limit}) + chr(10))
        ledger.flush()
        os.fsync(ledger.fileno())
    return RunCallBudget(path, limit)

class RunCallBudget:
    def __init__(self, path, limit):
        self.path = Path(path)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 0:
            raise ValueError('run call limit must be a nonnegative integer')
        self.limit = limit
        if not self.path.is_file():
            raise ValueError('budget ledger must be pre-created by the supervisor')

    def remaining(self):
        # Snapshot only: other processes can reserve immediately afterwards.
        with self.path.open('r', encoding='utf-8') as ledger:
            fcntl.flock(ledger.fileno(), fcntl.LOCK_SH)
            rows = [json.loads(line) for line in ledger if line.strip()]
            if not rows or rows[0] != {'version': 1, 'limit': self.limit}:
                raise ValueError('budget ledger header or limit mismatch')
            if any(set(row) != {'pid', 'time_ns'} for row in rows[1:]):
                raise ValueError('invalid budget ledger record')
            return max(0, self.limit - (len(rows) - 1))

    def available(self):
        # Advisory preflight only: reservation remains the atomic authority.
        return self.remaining() > 0

    def reserve(self):
        # The ledger is append-only. A crash consumes the reservation rather than
        # permitting a duplicate paid request. All workers must share this inode.
        with self.path.open('r+', encoding='utf-8') as ledger:
            fcntl.flock(ledger, fcntl.LOCK_EX)
            rows = [json.loads(line) for line in ledger if line.strip()]
            if not rows or rows[0] != {'version': 1, 'limit': self.limit}:
                raise ValueError('budget ledger header or limit mismatch')
            if any(set(row) != {'pid', 'time_ns'} for row in rows[1:]):
                raise ValueError('invalid budget ledger record')
            if len(rows) - 1 >= self.limit: raise CallLimitReached('run call limit reached')
            ledger.seek(0, os.SEEK_END)
            ledger.write(json.dumps({'pid': os.getpid(), 'time_ns': time.time_ns()}) + '\n')
            ledger.flush()
            os.fsync(ledger.fileno())


def pilot_limits(provenance):
    """Validate a bounded symmetric two-episode pilot budget."""
    episode = provenance.get("episode_call_limit", 12)
    if type(episode) is not int or not 1 <= episode <= 128:
        raise ValueError("pilot episode call limit must be an integer from 1 to 128")
    total = provenance.get("run_call_limit")
    if type(total) is not int or total != 2 * episode:
        raise ValueError("pilot total call limit must equal twice the episode limit")
    return episode, total


def bind_pilot_budget(provenance, review):
    episode, total = pilot_limits(provenance)
    reviewed = review.get("episode_call_limit", 12)
    if type(reviewed) is not int or reviewed != episode:
        raise ValueError("pilot call limit differs from reviewed protocol")
    return episode, total
