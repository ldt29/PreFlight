"""Explicit natural-language target roles; never simulator object state."""
import re

def validate_roles(obj,dest):
    obj=obj.strip().lower() if isinstance(obj,str) else ''
    dest=dest.strip().lower() if isinstance(dest,str) else ''
    if not obj or not dest or len(obj)>80 or len(dest)>80 or obj==dest:
        raise ValueError('invalid task target roles')
    return obj,dest

def select_target(candidates,role,obj,dest):
    if role not in (obj,dest):raise ValueError('unknown target role')
    # Same-class roles need explicit target attribution even for destination.
    # A class label alone is not an identity or physical-ground-truth check.
    obj_class=obj.split()[-1]
    same_class=obj_class==dest.split()[-1]
    if same_class and sum(c.get('is_target') is True for c in candidates)>1:
        return []
    hits=[]
    for c in candidates:
        label=str(c.get('label','')).strip().lower()
        if re.search(r'(?<!\w)'+re.escape(role)+r'(?!\w)',label) and (not same_class and role==dest or c.get('is_target') is True):hits.append(c)
    if hits or not same_class:
        return hits
    # A detector may label the unique query-selected instance merely 'bowl'.
    # Never choose among multiple selected instances or infer from coordinates.
    generic=[c for c in candidates if str(c.get('label','')).strip().lower()==obj_class and c.get('is_target') is True]
    return generic if len(generic)==1 else []
