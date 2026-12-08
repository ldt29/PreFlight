"""Observable per-action approach handoff, no independent IK/collision check."""
import hashlib
import numpy as np
from scipy.spatial.transform import Rotation
from xr1_relative_edit import GAIN, nominal_path
from xr1_relative_phase import STANDOFF_M, minimum_range

# DEV31-chunk public source-region closing error: max13.174mm; add2mm,
# round upward to5mm =>20mm. This is a conservative proxy, not an error bound.
TRACKING_MARGIN_M = .020
PROFILE = 'relative_public_stepwise_handoff_v1'


class RelativeExecutionGuard:
    def __init__(self, context, source_obs, phase_gate):
        self.phase_gate = phase_gate
        self.handoff = None
        self.events = []
        self.cloud_world = None
        self.source_reference = context.get('observation_id')
        try:
            points = np.asarray(context['entry']['region_points_base_m'], dtype=float)
            if points.ndim != 2 or points.shape[1:] != (3,) or not 25 <= len(points) <= 9409 or not np.isfinite(points).all():
                raise ValueError('invalid source region')
            _, base, rotation = self.pose(source_obs)
            self.cloud_world = rotation.apply(points) + base
        except (KeyError, ValueError, TypeError):
            self.stop('execution_range_evidence_unavailable', 0)

    @staticmethod
    def pose(obs):
        ee = np.asarray(obs['state.end_effector_position_relative'], dtype=float)
        base = np.asarray(obs['state.base_position'], dtype=float)
        quat = np.asarray(obs['state.base_rotation'], dtype=float)
        if (ee.shape != (3,) or base.shape != (3,) or quat.shape != (4,)
                or not all(np.isfinite(v).all() for v in (ee, base, quat))
                or abs(np.linalg.norm(quat)-1) > .01):
            raise ValueError('invalid current public pose')
        return ee, base, Rotation.from_quat(quat)

    def stop(self, reason, index):
        if self.handoff is None:
            self.handoff = {'reason': reason, 'action_index': index}
        self.phase_gate.stopped = self.phase_gate.stopped or reason

    def choose(self, obs, sampled, native, index, control_step, *, closed=False, holding=False):
        row = {'action_index': index, 'control_step': control_step,
               'standoff_m': STANDOFF_M, 'nominal_tracking_margin_m': TRACKING_MARGIN_M,
               'source_observation_ref': self.source_reference}
        if self.handoff is None:
            try:
                ee, base, rotation = self.pose(obs)
                action = np.asarray(sampled, dtype=float)
                if action.shape != (12,) or not np.isfinite(action).all():
                    raise ValueError('invalid sampled action')
                current = rotation.apply(ee) + base
                following = rotation.apply(ee + np.clip(action[:3], -1, 1)*GAIN) + base
                distance = float(np.min(np.linalg.norm(self.cloud_world-current, axis=-1)))
                minimum = minimum_range(current, following[None, :], self.cloud_world)
                row.update(observed_source_region_range_m=distance, next_nominal_source_region_range_m=minimum,
                           public_pose_sha256=hashlib.sha256(np.concatenate([ee, base, rotation.as_quat()]).tobytes()).hexdigest())
                if self.phase_gate.stopped is not None or closed or holding or native[6] >= .5:
                    self.stop('execution_native_phase_handoff', index)
                elif distance <= STANDOFF_M:
                    self.stop('execution_observed_standoff_reached', index)
                elif minimum <= STANDOFF_M + TRACKING_MARGIN_M:
                    self.stop('execution_tracking_margin_handoff', index)
            except (KeyError, ValueError, TypeError):
                self.stop('execution_public_geometry_unavailable', index)
        selected = native if self.handoff is not None else sampled
        row.update(source='native_handoff' if self.handoff is not None else 'guided_sample',
                   handoff=self.handoff,
                   differs_from_native=not np.array_equal(np.asarray(selected), np.asarray(native)))
        self.events.append(row)
        return selected

    def qualify(self, native, planned, consumed, source_ee, sampler_metadata, *, issued_count=None):
        """Keep sampled, scheduled and actually consumed effects distinct."""
        if type(consumed) is not int or not 1 <= consumed <= 16:
            raise ValueError('invalid consumed prefix count')
        issued_count = consumed if issued_count is None else issued_count
        issued = np.asarray(planned).copy()
        issued[consumed:] = np.asarray(native)[consumed:]  # placeholders are explicitly unissued
        changes = np.any(issued[:consumed] != np.asarray(native)[:consumed], axis=1)
        nominal = nominal_path(issued, source_ee) - nominal_path(native, source_ee)
        metadata = dict(sampler_metadata)
        metadata.update(sampler_selected_guidance=bool(sampler_metadata.get('active')),
                        execution_profile=PROFILE, execution_handoff=self.handoff,
                        execution_step_checks=self.events[:issued_count], selected_steps=16,
                        issued_steps=issued_count, consumed_steps=consumed,
                        consumed_guidance_steps=int(changes.sum()), active=bool(changes.any()),
                        sampled_nominal_endpoint_offset_base_m=sampler_metadata.get('realized_nominal_endpoint_offset_base_m'),
                        sampled_nominal_max_path_offset_m=sampler_metadata.get('realized_nominal_max_path_offset_m'),
                        realized_nominal_endpoint_offset_base_m=nominal[consumed-1].tolist(),
                        realized_nominal_max_path_offset_m=float(np.max(np.linalg.norm(nominal[:consumed], axis=1))),
                        execution_scope='Per-step public source-region range and calibrated nominal next action; no target/contact/IK/scene-collision proof.')
        if not metadata['active']:
            metadata['reason'] = 'execution_native_handoff_without_consumed_edit'
        return issued, metadata
