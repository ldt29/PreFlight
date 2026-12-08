"""Offline-only decision aid: never controls robot or invokes a model."""
import math
import numbers
from core import triangulate

def _pixel(value):
    return (isinstance(value, (list,tuple)) and len(value)==2 and
            all(isinstance(x,numbers.Real) and not isinstance(x,bool) and math.isfinite(x) and 0 <= x < 256 for x in value))

def assess(left, right, remaining_calls, left_frame, right_frame, current_step, reserve_calls=1):
    """Evaluate one observed pair and report a bounded, non-executing next step.

    At least one planned future call is reserved by default. A fresh-view
    proposal requires at least one decision and two point calls; actual cost may be higher;
    it is not an automatic robot movement or a depth estimate.
    """
    if type(remaining_calls) is not int or type(reserve_calls) is not int or remaining_calls < 0 or reserve_calls < 0:
        raise ValueError('invalid call counts')
    def frame_ok(frame, camera):
        return (isinstance(frame,dict) and frame.get('camera') == camera and
                type(frame.get('step')) is int and frame['step'] >= 0 and
                isinstance(frame.get('capture_id'),str) and bool(frame['capture_id'].strip()))
    same_frame = (type(current_step) is int and current_step >= 0 and frame_ok(left_frame,'left') and frame_ok(right_frame,'right')
                  and left_frame['step'] == right_frame['step'] == current_step
                  and left_frame['capture_id'] == right_frame['capture_id'])
    valid_left, valid_right = _pixel(left), _pixel(right)
    result = {'left_valid':valid_left,'right_valid':valid_right,'same_capture':bool(same_frame),
              'remaining_calls_estimate':remaining_calls,'reserve_calls_estimate':reserve_calls,
              'budget_note':'Estimates only; live ledger must be checked before any call.',
              'provenance_note':'Caller-supplied frame metadata must be bound to real observation capture by the runtime.',
              'motion_authorized':False}
    if not same_frame:
        result.update(status='stale_or_unverified_frames',reason='camera identity, capture id, or current simulator step is missing or inconsistent')
    elif valid_left and valid_right:
        try:
            geometry=triangulate(left,right)
        except ValueError as exc:
            result.update(status='rejected_pair', reason=str(exc))
        else:
            result.update(status='geometric_candidate', geometry=geometry,
                          warning='Geometric consistency does not prove common surface, visibility, calibration, reachability, safety or task success; no motion is authorized.')
            return result
    else:
        result.update(status='missing_or_invalid_view', reason='one or both pixels are unavailable or invalid')
    if remaining_calls-reserve_calls >= 3:
        result['suggestion']='consider_reobserve_or_change_view_then_reground_both'
        result['suggestion_note']='A planner must choose any bounded, safe view change from current observations; three calls are only a lower bound and no depth or motion is inferred.'
    else:
        result['suggestion']='return_uncertain_to_planner'
        result['suggestion_note']='Insufficient calls for the three-call proposal while preserving the stated reserve.'
    return result
