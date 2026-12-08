"""Try decreasing sampler strengths; evaluation must enforce all admission guards."""
def backtrack(strength, evaluate):
    if strength not in (1,5): raise ValueError("unsupported strength")
    attempts=[]
    for scale in (1.0,0.25,0.0625,0.015625):
        action, diagnostic = evaluate(float(strength)*scale)
        attempts.append(diagnostic)
        if diagnostic["accepted"]:
            return action, attempts
    return None, attempts
