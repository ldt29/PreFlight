"""Task-agnostic interpretation of a short native candidate continuation."""
RULE = (
    '\nInterpret the candidate as a short, partial native continuation, not a trajectory that must finish the approach in this chunk. '
    'The red points describe the nominal EE reference site, not fingertip contact points. '
    'Compare the whole4/8/12/16 path, the visible gripper and current depth with the intended physical part. '
    'A remaining gap between candidate16 and a surface or its stand-off point is not by itself evidence that this continuation is wrong. '
    'The stand-off fields describe a geometric endpoint prior; they do not establish that an edit is needed. '
    'Keep proposing guidance by default during eligible approach. If the current visible path/gripper/depth comparison instead supports that the native continuation is already appropriate, '
    'use the existing candidate_on_target veto with the exact bound refs and a concrete current comparison. '
    'Otherwise choose the coarse correction for the observable mismatch. Do not infer contact, grasp, collision clearance or future success from the drawn path.\n'
)
