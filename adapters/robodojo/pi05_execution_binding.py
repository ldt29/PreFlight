"""Dojo native-command binding for the prepared execution guard.

Owns no agent prompt, model, target selection or sampler. Native packing,
public state and existing admission are supplied by the benchmark adapter.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
from pi05_dispatch_receipts import digest as wire_digest
from pi05_execution_standoff import digest, ExecutionStandOff


class BoundPrefix:
    def __init__(self, *, chunk, candidate, sampled, pack, emit, output,
                 public, guard_kwargs=None, forced_native_reason=None):
        self.chunk = chunk; self.pack = pack; self.emit = emit; self.output = Path(output)
        self.candidate = np.asarray(candidate).copy(); self.sampled = np.asarray(sampled).copy()
        if (self.candidate.ndim != 2 or self.candidate.shape != self.sampled.shape or
                self.candidate.shape[1] != 14 or self.candidate.dtype != self.sampled.dtype or
                not np.isfinite(self.candidate).all() or not np.isfinite(self.sampled).all()):
            raise ValueError('native prefix provenance')
        self.native_commands = pack(self.candidate)
        self.sampled_commands = pack(self.sampled)
        if len(self.native_commands) != len(self.candidate) or len(self.sampled_commands) != len(self.candidate):
            raise ValueError('native pack prefix length')
        self.candidate.flags.writeable = False; self.sampled.flags.writeable = False
        self.public = public; self.index = 0; self.pending = None; self.sealed = False; self.stopped = False
        self.receipts = []; self.effective = []; self.last_counter = None
        self.forced_native_reason = forced_native_reason
        self.guard = None
        if guard_kwargs is not None:
            try:
                self.guard = ExecutionStandOff(candidate=self.candidate, selected=self.sampled, **guard_kwargs)
            except (ValueError, KeyError, TypeError) as exc:
                self.forced_native_reason = 'execution_guard_unavailable:'+str(exc)
        elif digest(self.candidate) != digest(self.sampled):
            self.forced_native_reason = self.forced_native_reason or 'changed_prefix_without_execution_guard'

    def select(self, request):
        if self.sealed or self.stopped or self.pending is not None or self.index >= len(self.candidate):
            raise RuntimeError('pending/closed execution prefix; do not retry command')
        i = self.index
        if set(request) != {'proposed_command', 'before_counter'}:
            raise ValueError('execution request whitelist')
        if wire_digest(request['proposed_command']) != wire_digest(self.sampled_commands[i]):
            raise ValueError('client proposed command differs from sampled command')
        counter = request['before_counter']
        if type(counter) is not int or counter < 0 or (self.last_counter is not None and counter != self.last_counter):
            raise ValueError('native command counter provenance')
        state = self.public()
        if state['counter'] != counter:
            raise ValueError('latest public robot observation is not at dispatcher counter')
        if self.guard is not None:
            action, row = self.guard.propose(self.sampled[i], state)
        else:
            action = self.candidate[i].copy()
            row = {'index':i, 'handoff':self.forced_native_reason,
                   'effective_command_hash':digest(action), 'native_command_hash':digest(self.candidate[i]),
                   'public_observation_ref':state.get('observation_ref'), 'public_counter':counter,
                   'scope':'exact native candidate; no range/clearance claim'}
        command = self.pack(action[None])[0]
        row = dict(row, event='execution_selection', chunk=self.chunk,
                   sampled_wire_hash=wire_digest(self.sampled_commands[i]),
                   effective_wire_hash=wire_digest(command), before_counter=counter,
                   effective_physical=action.tolist())
        self.pending = (action.copy(), row)
        self.emit(row)
        return {'command':command, 'chunk':self.chunk, 'index':i,
                'sampled_wire_hash':row['sampled_wire_hash'],
                'effective_wire_hash':row['effective_wire_hash'], 'handoff':row['handoff']}

    def acknowledge(self, request):
        if self.pending is None or self.sealed:
            raise RuntimeError('no unique issued command to acknowledge')
        if set(request) != {'effective_wire_hash','before_counter','after_counter','executed'}:
            raise ValueError('execution receipt whitelist')
        action, row = self.pending
        if (request['effective_wire_hash'] != row['effective_wire_hash'] or
                type(request['executed']) is not bool or
                type(request['before_counter']) is not int or type(request['after_counter']) is not int or
                request['before_counter'] != row['before_counter'] or
                request['after_counter']-request['before_counter'] != int(request['executed'])):
            self.sealed = True
            raise RuntimeError('execution acknowledgement uncertain; do not retry command')
        if self.guard is not None:
            self.guard.acknowledge(command_hash=digest(action),
                                   before_counter=request['before_counter'], after_counter=request['after_counter'],
                                   executed=request['executed'], terminal=False)
        receipt = dict(row, event='execution_consumed_receipt', **request,
                       changed_consumed=bool(request['executed'] and digest(action) != digest(self.candidate[self.index])))
        self.receipts.append(receipt)
        if request['executed']:
            self.effective.append(action.copy())
        self.last_counter = request['after_counter']; self.pending = None; self.index += 1
        self.stopped = not request['executed']
        self.emit(receipt)
        return {'acknowledged':True, 'chunk':self.chunk,'index':row['index'],
                'changed_consumed':receipt['changed_consumed']}

    def seal(self, reason):
        if self.sealed:
            raise RuntimeError('prefix already sealed or execution uncertain')
        if self.pending is not None:
            raise RuntimeError('unacknowledged native dispatch; preserve pending record')
        effective = (np.stack(self.effective) if self.effective else
                     np.empty((0,14), dtype=self.candidate.dtype))
        # A non-consumed command must be the last acknowledgement, otherwise
        # candidate indices would no longer represent one consumed prefix.
        consumed = [x['executed'] for x in self.receipts]
        if False in consumed and consumed.index(False) != len(consumed)-1:
            raise ValueError('non-prefix consumption')
        path = self.output/('chunk_%04d_execution.npz'%self.chunk)
        with path.open('xb') as stream:
            np.savez_compressed(stream, effective_consumed_physical=effective,
                                effective_issued_physical=(np.array([x['effective_physical'] for x in self.receipts],dtype=self.candidate.dtype).reshape(-1,14)),
                                native_candidate_consumed_physical=self.candidate[:len(effective)],
                                sampled_physical=self.sampled,
                                guard_surface_cloud_world=(self.guard.cloud if self.guard else np.empty((0,3))),
                                guard_candidate_tcp_world=(self.guard.cpath if self.guard else np.empty((0,2,3))),
                                guard_sampled_tcp_world=(self.guard.spath if self.guard else np.empty((0,2,3))))
        record = {'event':'execution_prefix_complete','chunk':self.chunk,'reason':reason,
                  'sampled_prefix':len(self.sampled), 'issued':len(self.receipts), 'consumed':len(effective),
                  'changed_consumed':sum(x['changed_consumed'] for x in self.receipts),
                  'effective_wire_hashes':[x['effective_wire_hash'] for x in self.receipts if x['executed']],
                  'sampled_wire_hashes':[wire_digest(x) for x in self.sampled_commands],
                  'archive':str(path),'archive_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                  'scope':'native dispatcher acknowledgements; no achieved-motion, grasp, task-success or causal-effect claim'}
        self.emit(record); self.sealed = True
        return record
