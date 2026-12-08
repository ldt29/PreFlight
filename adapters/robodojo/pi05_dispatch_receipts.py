"""Prepared evaluator-side command receipts; never sent to the runtime agent.

A returned native dispatcher call plus its command-counter increment establishes
consumption by that dispatcher, not achieved motion/contact or task outcome.
No reward, termination reason, object state or success value is inspected.
"""
import hashlib
import json
import time
import numpy as np


def digest(value):
    def numbers(v):
        if isinstance(v, np.ndarray):
            return numbers(v.tolist())
        if isinstance(v, np.generic):
            return numbers(v.item())
        if isinstance(v, dict):
            return {str(k): numbers(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)):
            return [numbers(x) for x in v]
        return v
    raw = json.dumps(numbers(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


class DispatchReceipts:
    def __init__(self, emit, command_counter):
        self.emit = emit
        self.command_counter = command_counter
        self.chunk = 0
        self.active = None

    def _emit(self, event, **values):
        self.emit({'event': event, 'clock': 'evaluator_process_monotonic',
                   'time_s': time.monotonic(), **values})

    def close(self, reason):
        if self.active is not None:
            self._emit('consumed_prefix', chunk=self.active['chunk'], issued=self.active['issued'],
                       consumed=self.active['consumed'] if not (self.active['unknown'] or self.active['mismatches']) else None,
                       known_returned_counter_increments=self.active['consumed'],
                       unknown_dispatches=self.active['unknown'], returned_dispatches=self.active['returned'],
                       provenance_mismatches=self.active['mismatches'], reason=reason,
                       scope='dispatcher-return/counter evidence only; unconsumed suffix stays unexecuted; no achieved-motion or task-outcome claim')
            self.active = None

    def model_call(self, original, *args, **kwargs):
        name = kwargs.get('func_name', args[0] if args else None)
        result = original(*args, **kwargs)
        if name == 'reset':
            self.close('policy_reset');self.chunk = 0
        elif name == 'get_action_batch':
            self.close('next_chunk_requested')
            if not isinstance(result, (list, tuple)) or len(result) != 1:
                self._emit('unsupported_receipt_shape', scope='only one registered environment supported')
                return result
            commands = result[0]
            self.active = {'chunk': self.chunk, 'issued': len(commands), 'consumed': 0, 'returned': 0,
                           'mismatches': 0, 'unknown': 0, 'commands': [digest(c) for c in commands]}
            self._emit('issued_chunk', chunk=self.chunk, issued=len(commands),
                       command_hashes=list(self.active['commands']), action_space='native robot joint-target dictionaries')
            self.chunk += 1
        return result

    def attest_effective_next(self, selected):
        """Prospective guarded profile: retain original issue, bind hybrid command."""
        active = self.active
        if active is None:
            raise ValueError('effective command without an issued prefix')
        index = active['returned']
        if (selected['chunk'] != active['chunk'] or selected['index'] != index or index >= active['issued'] or
                selected['sampled_wire_hash'] != active['commands'][index] or
                selected['effective_wire_hash'] != digest(selected['command'])):
            raise ValueError('effective command source/index/hash mismatch')
        self._emit('effective_command', chunk=active['chunk'], issued_index=index,
                   sampled_command_sha256=active['commands'][index],
                   effective_command_sha256=selected['effective_wire_hash'], handoff=selected['handoff'])
        active['commands'][index] = selected['effective_wire_hash']

    def dispatch(self, original, *args, **kwargs):
        commands = kwargs.get('actions_list', args[0] if args else None)
        command_hash = digest(commands[0]) if isinstance(commands, (list, tuple)) and len(commands) == 1 else None
        active = self.active
        index = active['returned'] if active else None
        bound = bool(active is not None and index < active['issued'] and command_hash == active['commands'][index])
        before = int(self.command_counter())
        try:
            result = original(*args, **kwargs)
        except BaseException as exc:
            if active is not None:
                active['unknown'] += 1
            self._emit('dispatch_exception', chunk=active['chunk'] if active else None,
                       issued_index=index, command_sha256=command_hash, provenance_bound=bound,
                       consumed=None, error_type=type(exc).__name__, scope='counter increment alone cannot establish returned dispatch consumption')
            raise
        after = int(self.command_counter());delta = after-before
        consumed = delta if delta in (0, 1) else None
        self._emit('returned_dispatch', chunk=active['chunk'] if active else None,
                   issued_index=index, command_sha256=command_hash, provenance_bound=bound,
                   counter_before=before, counter_after=after, consumed=consumed,
                   scope='native dispatcher returned; not achieved physical motion')
        if active is not None:
            active['returned'] += 1
            active['mismatches'] += int(not bound)
            if consumed is not None:
                active['consumed'] += consumed
            else:
                active['unknown'] += 1
        return result

    def install(self, env):
        """Install only on a new registered evaluator instance, never live jobs."""
        original_model, original_dispatch = env.model_client.call, env.take_action_batch
        env.model_client.call = lambda *a, **k: self.model_call(original_model, *a, **k)
        env.take_action_batch = lambda *a, **k: self.dispatch(original_dispatch, *a, **k)
        return {'model_call':original_model, 'dispatch':original_dispatch}
