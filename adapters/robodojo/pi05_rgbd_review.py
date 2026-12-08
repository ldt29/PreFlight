"""Optional local sensor delivery wrapper, before exact wire capture.

No agent decisions, target choices or checks live here. All input is supplied
by the same observation/candidate source as the caller's native controller.
"""
from pi05_rgbd_packet import append_panels

LEGEND = ('The appended sensor rows show current policy-visible head, left wrist and right wrist RGB-D. '
          'View names, calibration, original pixel sizes, panel locations, metre depth samples and invalid pixels '
          'are declared in rgbd_sensor_packet. Depth is optical-axis Z from the benchmark camera API, not object '
          'identity, grasp, contact or collision clearance. The display has a fixed 0..3 metre scale; black is invalid, '
          'not free space. Legacy text saying depth is unknown refers only to RGB inference; these declared camera '
          'measurements are available. Original decision-panel coordinates are unchanged; do not report appended-panel '
          'coordinates as original-head target pixels. Yellow/cyan paths, if supplied, are unexecuted nominal left/right '
          'TCP projections, not evidence for object identity or clearance. A missing overlay supplies no candidate information. ')


class RgbdReview:
    def __init__(self, inner, backend_module, supplier, *, candidate_blind):
        self.inner = inner
        self.backend = backend_module
        self.supplier = supplier
        self.candidate_blind = bool(candidate_blind)

    def __call__(self, request, image, effort):
        frames, refs, paths, candidate_ref = self.supplier()
        # Identity-only rechecks retain independent visual inputs, not C as an
        # identity oracle. Other calls receive C only if their old API declared it.
        identity = request.get('scope') == 'image identity hypothesis; no task success or contact'
        candidate_supplied = (request.get('candidate_information_available') is True or
                              request.get('candidate_prior') is not None)
        show = candidate_supplied and not identity and not self.candidate_blind
        png, metadata = append_panels(image, frames, refs,
                                     candidate_world=paths if show else None,
                                     candidate_ref=candidate_ref if show else None)
        delivered = dict(request, rgbd_sensor_packet=metadata)
        old = self.backend.PROMPT
        try:
            self.backend.PROMPT = LEGEND+old
            # Inner telemetry captures the augmented request/image/prompt that
            # the provider actually receives, including all control masks.
            return self.inner(delivered, png, effort)
        finally:
            self.backend.PROMPT = old
