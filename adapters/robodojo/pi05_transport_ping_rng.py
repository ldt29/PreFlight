"""Use transport-only entropy for websocket12 heartbeat payloads.

The native protocol method/cadence/timeouts/retry and masking code are unchanged.
Only its process-local `random` symbol is isolated from the simulator's global
Python MT RNG. No package file, stdlib RNG, simulation seed or other process is
modified. This also covers pings during connection handshakes and reconnects.
"""
import hashlib
import inspect
from pathlib import Path
import random


class _HeartbeatEntropy:
    def __init__(self):
        self._entropy = random.SystemRandom()
        self.calls = 0

    def getrandbits(self, bits):
        if bits != 32:
            raise ValueError('unregistered websocket heartbeat RNG use')
        value = self._entropy.getrandbits(bits)
        self.calls += 1
        return value


def install():
    import websockets
    from websockets.legacy import protocol
    if websockets.__version__ != '12.0':
        raise ValueError('unregistered native websocket version')
    existing = getattr(protocol, '_memguide_heartbeat_entropy', None)
    if existing is not None:
        if protocol.random is not existing:
            raise ValueError('transport entropy binding changed')
        return status()
    if protocol.random is not random:
        raise ValueError('native websocket RNG binding was already modified')
    source = Path(inspect.getfile(protocol)).read_bytes()
    # Source validation is a guard, not permission to support arbitrary versions.
    if b'random.getrandbits(32)' not in source:
        raise ValueError('native heartbeat RNG source mismatch')
    entropy = _HeartbeatEntropy()
    protocol._memguide_heartbeat_entropy = entropy
    protocol._memguide_heartbeat_source_sha256 = hashlib.sha256(source).hexdigest()
    protocol.random = entropy
    return status()


def status():
    from websockets.legacy import protocol
    entropy = protocol._memguide_heartbeat_entropy
    if protocol.random is not entropy:
        raise ValueError('transport entropy binding changed')
    return {'implementation': 'websockets12 legacy protocol process-local entropy binding',
            'native_protocol_source_sha256': protocol._memguide_heartbeat_source_sha256,
            'heartbeat_payload_draws': entropy.calls,
            'entropy': 'SystemRandom for transport payloads only; global Python MT unchanged',
            'native_ping_method_unchanged': True,
            'cadence_timeouts_retries_request_budget_unchanged': True,
            'simulation_seeds_and_other_processes_unchanged': True}
