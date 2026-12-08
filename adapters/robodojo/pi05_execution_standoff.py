"""Prepared per-command public-surface guard; not imported by current actors.

The caller must supply fresh public robot/FK state and native dispatcher
acknowledgements. A native handoff does not certify native-policy clearance.
The range proxy concerns a nominated camera surface, not all scene geometry.
"""
import hashlib
import numpy as np


def digest(a):
    x = np.ascontiguousarray(a)
    return hashlib.sha256(str((x.dtype.str, x.shape)).encode()+x.tobytes()).hexdigest()


def finite(a, shape):
    x = np.asarray(a)
    if x.shape != shape or x.dtype.kind not in 'fiu' or not np.isfinite(x).all():
        raise ValueError('finite shape required')
    return x


def segment_clearance(start, end, cloud):
    start = finite(start, (3,)); end = finite(end, (3,))
    cloud = np.asarray(cloud, float)
    if cloud.ndim != 2 or cloud.shape[1] != 3 or not len(cloud) or not np.isfinite(cloud).all():
        raise ValueError('public surface cloud required')
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        direction = end-start; length2 = float(direction@direction)
        t = np.clip((cloud-start)@direction/length2, 0., 1.) if length2 > 0 else np.zeros(len(cloud))
        result=float(np.min(np.linalg.norm(cloud-(start+t[:, None]*direction), axis=1)))
    if not np.isfinite(result):raise ValueError('nonfinite surface clearance')
    return result


class ExecutionStandOff:
    """Latch to the exact stored native suffix on a failed/unknown check.

    Explicit proposal/ack separation prevents counting an issued command as
    consumed or silently retrying an uncertain dispatcher call. Numeric policy
    values are caller-registered; this helper does not select them.
    """
    def __init__(self, *, candidate, selected, candidate_tcp_world, selected_tcp_world,
                 surface_cloud_world, arm, source_ref, candidate_ref, frame_ref,
                 stand_off_m, tracking_margin_m):
        c = np.asarray(candidate); s = np.asarray(selected)
        if c.ndim != 2 or c.shape != s.shape or c.shape[1] != 14 or c.dtype != s.dtype:
            raise ValueError('native command candidate/selected provenance')
        finite(c, c.shape); finite(s, s.shape)
        if arm not in ('left', 'right') or not all(isinstance(x, str) and x for x in (source_ref, candidate_ref, frame_ref)):
            raise ValueError('explicit arm/frame/provenance required')
        for value in (stand_off_m, tracking_margin_m):
            if not np.isfinite(value) or value < 0:
                raise ValueError('nonnegative registered limits required')
        if stand_off_m <= 0:
            raise ValueError('positive stand-off required')
        self.candidate = c.copy(); self.selected = s.copy()
        self.cpath = finite(candidate_tcp_world, (len(c), 2, 3)).copy()
        self.spath = finite(selected_tcp_world, (len(c), 2, 3)).copy()
        self.cloud = np.asarray(surface_cloud_world, float).copy()
        segment_clearance(self.spath[0, 0], self.spath[0, 0], self.cloud)
        for bound in (self.candidate, self.selected, self.cpath, self.spath, self.cloud):
            bound.flags.writeable = False
        self.arm = 0 if arm == 'left' else 1
        self.source_ref, self.candidate_ref, self.frame_ref = source_ref, candidate_ref, frame_ref
        self.threshold = float(stand_off_m+tracking_margin_m)
        self.stand_off_m, self.tracking_margin_m = float(stand_off_m), float(tracking_margin_m)
        self.index = 0; self.pending = None; self.closed = False; self.handoff = None
        self.last_counter = None; self.last_observation = None; self.receipts = []

    def propose(self, proposed, public):
        if self.closed or self.pending is not None or self.index >= len(self.candidate):
            raise RuntimeError('closed or unacknowledged execution; do not retry')
        i = self.index
        if digest(proposed) != digest(self.selected[i]):
            raise ValueError('selected command provenance mismatch')
        reason = None; clearances = {}
        try:
            if public['frame_ref'] != self.frame_ref or public['candidate_ref'] != self.candidate_ref:
                raise ValueError('frame_or_candidate_mismatch')
            if type(public['counter']) is not int or public['counter'] < 0:
                raise ValueError('public_counter_invalid')
            if self.last_counter is not None and public['counter'] != self.last_counter:
                raise ValueError('public_counter_not_current')
            if not public['observation_ref'] or public['observation_ref'] == self.last_observation:
                raise ValueError('public_observation_not_current')
            if i == 0 and public['observation_ref'] != self.source_ref:
                raise ValueError('source_observation_mismatch')
            ee = finite(public['tcp_world_m'], (2, 3))
            gripper = finite(public['gripper'], (2,))
            if public['phase'] != 'approach' or public['grasp_confirmed'] is not False or np.min(gripper) < .9:
                raise ValueError('approach_scope_unavailable')
            if np.min(self.candidate[i, [6, 13]]) < .9 or np.min(self.selected[i, [6, 13]]) < .9:
                raise ValueError('predicted_gripper_closure_handoff')
            clearances = {'current_m': segment_clearance(ee[self.arm], ee[self.arm], self.cloud),
                          'selected_segment_m': segment_clearance(ee[self.arm], self.spath[i, self.arm], self.cloud),
                          'candidate_segment_m': segment_clearance(ee[self.arm], self.cpath[i, self.arm], self.cloud)}
            if min(clearances.values()) < self.threshold:
                reason = 'surface_stand_off_handoff'
        except (ValueError, KeyError, TypeError) as exc:
            reason = 'public_evidence_unavailable:'+str(exc)
        if self.handoff is None and reason is not None:
            self.handoff = reason
        command = (self.candidate[i] if self.handoff else self.selected[i]).copy()
        record = {'index': i, 'source_ref': self.source_ref, 'candidate_ref': self.candidate_ref,
                  'public_observation_ref': public.get('observation_ref'),
                  'public_counter': public.get('counter'), 'frame_ref': self.frame_ref,
                  'sampled_command_hash': digest(self.selected[i]), 'native_command_hash': digest(self.candidate[i]),
                  'effective_command_hash': digest(command), 'handoff': self.handoff,
                  'handoff_scope': 'remainder of this registered prefix; new chunk requires a fresh eligible review',
                  'stand_off_m': self.stand_off_m, 'tracking_margin_m': self.tracking_margin_m,
                  'clearance': clearances,
                  'scope': 'nominal TCP segment vs source-linked public surface; not all-scene collision or native-policy safety'}
        self.pending = record
        return command, dict(record)

    def acknowledge(self, *, command_hash, before_counter, after_counter, executed, terminal):
        if self.closed or self.pending is None:
            raise RuntimeError('no unique pending execution')
        row = self.pending
        if (command_hash != row['effective_command_hash'] or type(executed) is not bool or
                type(terminal) is not bool or type(before_counter) is not int or
                type(after_counter) is not int or before_counter != row['public_counter'] or
                after_counter-before_counter != int(executed)):
            self.closed = True
            raise RuntimeError('execution acknowledgement uncertain; do not retry command')
        receipt = dict(row, before_counter=before_counter, after_counter=after_counter,
                       executed=executed, terminal=terminal,
                       changed_consumed=executed and command_hash != row['native_command_hash'])
        self.receipts.append(receipt); self.pending = None
        self.last_counter = after_counter; self.last_observation = row['public_observation_ref']
        self.index += 1
        self.closed = terminal or not executed or self.index == len(self.candidate)
        return dict(receipt)
