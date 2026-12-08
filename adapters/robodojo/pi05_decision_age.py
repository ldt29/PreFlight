"""Telemetry only: do not use decision age as an admission criterion."""
import math, time

def review_with_age(*,review,request,image,effort,observation_received_s,log,clock=time.monotonic):
    try:
        return review(request,image,effort)
    finally:
        now=clock()
        age=now-observation_received_s if isinstance(observation_received_s,(int,float)) and not isinstance(observation_received_s,bool) and math.isfinite(observation_received_s) and math.isfinite(now) else None
        log({'event':'agent_decision_age','observation_to_decision_s':age,'observation_timestamp_scope':'policy observation received by adapter; not sensor capture','age_guard_version':'no_age_rejection_20261109'})


def log_final_decision_age(*, observation_received_s, admission, chunk, log, clock=time.monotonic):
    """Record the final chunk decision, including pre-review and error abstentions."""
    now = clock()
    age = (now - observation_received_s if isinstance(observation_received_s, (int, float))
           and not isinstance(observation_received_s, bool) and math.isfinite(observation_received_s)
           and isinstance(now, (int, float)) and not isinstance(now, bool) and math.isfinite(now) else None)
    log({'event': 'final_decision_age', 'chunk': chunk, 'admission': admission,
         'observation_to_decision_s': age,
         'observation_timestamp_scope': 'policy observation received by adapter; not sensor capture',
         'age_guard_version': 'no_age_rejection_20261109'})
