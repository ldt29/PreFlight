"""Bounded exact-input cache for expensive, observation-only perception calls."""
from collections import OrderedDict
import copy
import hashlib
import json
import threading


class PhaseToolCache:
    """Reuse only within a phase and only for identical model request bytes.

    An instance belongs to one episode. The digest covers the complete request,
    including image bytes, model options, and camera extrinsics where supplied.
    Results are copied at the boundary so a consumer cannot poison the cache.
    """
    def __init__(self, max_entries=12, max_bytes=64 * 1024 * 1024):
        if max_entries < 1 or max_bytes < 1:
            raise ValueError('cache bounds must be positive')
        self.max_entries, self.max_bytes = max_entries, max_bytes
        self._phase = None
        self._generation = 0
        self._items = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def begin_phase(self, phase):
        with self._lock:
            if phase != self._phase:
                self._items.clear()
                self._bytes = 0
                self._phase = phase
                self._generation += 1

    def clear(self):
        with self._lock:
            self._items.clear()
            self._bytes = 0
            self._phase = None
            self._generation += 1

    def call(self, url, path, body, loader):
        encoded = json.dumps([url, path, body], sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
        key = hashlib.sha256(encoded).digest()
        with self._lock:
            generation = self._generation
            found = self._items.get(key)
            if found is not None:
                self._items.move_to_end(key)
                return copy.deepcopy(found[0]), True
        result = loader(url, path, body)
        size = len(json.dumps(result, separators=(',', ':'), allow_nan=False).encode())
        with self._lock:
            if generation == self._generation and size <= self.max_bytes:
                previous = self._items.pop(key, None)
                if previous is not None:
                    self._bytes -= previous[1]
                self._items[key] = (copy.deepcopy(result), size)
                self._bytes += size
                while len(self._items) > self.max_entries or self._bytes > self.max_bytes:
                    _, (_, removed) = self._items.popitem(last=False)
                    self._bytes -= removed
        return result, False
