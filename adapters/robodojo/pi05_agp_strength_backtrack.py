"""Bounded sampler-strength search; all execution gates belong to evaluate."""
def select(evaluate, strengths=(.25,.125,.05)):
    if not strengths or any(type(x) not in (int,float) or x<=0 for x in strengths):
        raise ValueError('invalid strength schedule')
    attempts=[]
    for strength in strengths:
        payload, diagnostic=evaluate(float(strength))
        if not isinstance(diagnostic,dict) or type(diagnostic.get('accepted')) is not bool:
            raise ValueError('missing gate verdict')
        attempts.append(dict(diagnostic,strength=float(strength)))
        if diagnostic['accepted']:
            return payload,attempts
    return None,attempts
