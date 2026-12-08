"""Minimal decision shape gate before using any decision-derived phase evidence."""
def valid_review(d):
    if not isinstance(d,dict):return False
    if type(d.get('target_visible')) is not bool or type(d.get('intervene')) is not bool:return False
    if d.get('arm') not in ('left','right','none'):return False
    if type(d.get('strength')) not in (int,float) or d['strength'] not in (0,1,5):return False
    return all(isinstance(d.get(k),str) and bool(d[k]) for k in ('phase','reason','uncertainty','expected_effect','recheck'))
