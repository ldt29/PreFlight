"""Lossless canonical interpretation of v1.5 semantic declines.

Raw recorded decisions remain authoritative artifacts. Runtime and analysis
share this conservative classification; it does not certify observable truth.
"""


def canonical(semantic):
    raw=semantic.get('reason_category')
    if not semantic.get('veto'):
        return {'kind':'selection' if semantic.get('phase')=='approach' else 'host_handoff','category':None if semantic.get('phase')=='approach' else 'phase_handoff','raw_category':raw}
    if raw in {'phase_handoff','grasp_evidence_missing'}:
        return {'kind':'host_handoff','category':raw,'raw_category':raw}
    if raw=='native_adequate':
        return {'kind':'unvalidated_abstention','category':'native_adequacy_not_independently_corroborated','raw_category':raw,
            'scope':'No separately bound observable C0 adequacy comparison is present in this semantic schema. Correct-object agreement alone cannot establish fine adequacy. Raw reason retained; never silently count this as a valid agent veto.'}
    return {'kind':'agent_veto','category':raw,'raw_category':raw,
        'scope':'Structured observable-reason category only; semantic truth still requires image audit.'}
