"""Evidence policy for retaining approach credit across paced reviews."""
import numpy as np


def continuity(previous, current):
    if (previous['observation_ref'] == current['observation_ref'] or
            previous.get('head_rgb_sha256') and previous.get('head_rgb_sha256') == current.get('head_rgb_sha256')):
        return False, 'duplicate_observation'
    if previous['arm'] != current['arm']:
        return False, 'arm_changed'
    a=np.asarray(previous['point_world_m'],float); b=np.asarray(current['point_world_m'],float)
    if a.shape != (3,) or b.shape != (3,) or not np.isfinite(a).all() or not np.isfinite(b).all():
        return False, 'geometry_invalid'
    if np.linalg.norm(a-b) > .02:
        return False, 'part_geometry_changed'
    return True, 'pairwise_visual_identity_required'


def update_phase(latch, report):
    """Apply runtime handoff semantics without inventing an observation."""
    decision = (report.get('decision') or {}).get('output') or {}
    if not isinstance(decision, dict):
        decision = {}
    admission = report['admission']
    report['phase_state'] = {'observed_phase': decision.get('phase'), 'admission': admission,
        'review': 'not_due' if admission == 'v15_paced_review_not_due' else ('observed' if decision.get('phase') else 'unavailable')}
    if admission == 'v15_paced_review_not_due':
        report['stage_hysteresis_wait'] = {'reason':'no_new_review_no_observation_credit', 'hold':latch.hold, 'active':latch.active}
    elif decision.get('phase') != 'approach' or 'identity' in admission:
        report['stage_hysteresis_reset'] = latch.clear('phase_or_identity_evidence_unavailable')
