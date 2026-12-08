"""Additional current-view evidence for ambiguous same-class source roles."""
import io,math,re
import numpy as np
from PIL import Image
from pi05_scene_roles import select as select_roles
from pi05_identity_recheck import marked,check_identity
from pi05_multiobject_memory import shares_destination_class

PROMPT=("The crosshair marks a detector-proposed source object in the current robot camera image. "
        "Give a short, distinctive visible description of that exact object, including an appearance modifier "
        "and object noun. Do not infer contact, grasp, task completion or unobserved properties. "
        "If it is not clearly distinguishable, return null. Return JSON source_label and evidence. Request: ")

NOMINATION_DESCRIPTION_PROMPT=PROMPT.replace(
    'If it is not clearly distinguishable, return null.',
    'The request supplies expected_object_noun, an unverified class hypothesis used by the host label schema. '
    'If the visible object supports that class, end source_label with that exact noun, preceded by a distinctive visible appearance modifier. '
    'If the mark is on hardware, a different class, or cannot be distinguished, return null; do not force a class label. '
    'Do not infer contact, holding or completion.')

def distinctive(label,destination,excluded):
    if not isinstance(label,str) or not isinstance(destination,str) or not isinstance(excluded,dict):return False
    label=label.strip().lower();destination=destination.strip().lower()
    words=re.findall(r'[a-z0-9]+',label);dst=re.findall(r'[a-z0-9]+',destination)
    if len(words)<2 or len(label)>80 or not dst or words[-1]!=dst[-1] or label==destination or label in excluded:return False
    if set(words)&{'robot','gripper','finger','wrist','hand','arm','source','destination'}:return False
    return True

def needs_binding(candidates,destination,*,allow_descriptive=False):
    words=re.findall(r'[a-z0-9]+',destination.lower()) if isinstance(destination,str) else []
    selected=[c for c in candidates if isinstance(c,dict) and c.get('is_target') is True] if isinstance(candidates,list) else []
    if not words or len(selected)!=1:return False
    label=str(selected[0].get('label','')).strip().lower()
    if label in {words[-1],words[-1]+'s',words[-1]+'es'}:return True
    # Request the SAME extra evidence for descriptive same-class hypotheses.
    # This is only a review trigger; bind() still requires every existing
    # role, distinct-object, description and independent-grounding check.
    source_words=re.findall(r'[a-z0-9]+',label)
    return bool(allow_descriptive and len(source_words)>=2 and shares_destination_class(label,destination)
                and label!=destination.strip().lower())

def unique_near(candidates,point,max_distance=35.):
    if not isinstance(candidates,list):return False
    hits=[c for c in candidates if isinstance(c,dict) and c.get('is_target') is True]
    if len(hits)!=1:return False
    try:
        a=hits[0]['point_xy'];v=[float(a[0]),float(a[1]),float(point[0]),float(point[1])]
        return all(math.isfinite(x) for x in v) and math.dist(v[:2],v[2:])<=max_distance
    except (KeyError,TypeError,ValueError,IndexError):return False

def bind(agent,backend,image,candidates,instruction,destination,excluded,ground,evidence_path,*,candidate_context=False,candidate_prior=None):
    selected=[i for i,c in enumerate(candidates) if isinstance(c,dict) and c.get('is_target') is True]
    if len(selected)!=1 or len(candidates)<2:return {'status':'unavailable','reason':'ambiguous_detector_selection'}
    context={'candidate_context':True,'candidate_prior':candidate_prior} if candidate_context else {}
    plan=select_roles(agent,backend,image,candidates,instruction+' Current destination hypothesis: '+destination+'.',**context)
    if plan.get('status')!='selected_hypothesis' or plan.get('source_index')!=selected[0]:
        return {'status':'unavailable','reason':'role_selection_disagreement','role_review':plan}
    return _finish_binding(agent,backend,image,candidates,instruction,destination,excluded,ground,evidence_path,plan)


def needs_nomination(candidates,destination):
    """A new proposal route, never an override of valid selected-role binding."""
    if not isinstance(candidates,list) or not isinstance(destination,str):return False
    words=re.findall(r'[a-z0-9]+',destination.lower())
    if not words or needs_binding(candidates,destination,allow_descriptive=True):return False
    same_class=[c for c in candidates if isinstance(c,dict) and str(c.get('label','')).lower().split()[-1:]==[words[-1]]]
    return len(same_class)>=2


def nomination_due(chunk,state,*,confirmed_grasp,held_seen,last_nomination_chunk=None):
    """Bound extra role calls; opening values do not prove an empty gripper."""
    q=np.asarray(state,dtype=float)
    if type(chunk) is not int or chunk<0:return False
    schedule=last_nomination_chunk is None or (type(last_nomination_chunk) is int and 0<=last_nomination_chunk<=chunk and chunk-last_nomination_chunk>=4)
    return bool(schedule and q.shape==(14,)
                and np.isfinite(q).all() and np.all(q[[6,13]]>=.9)
                and confirmed_grasp is False and held_seen is False)


def nominate(agent,backend,image,candidates,instruction,destination,excluded,ground,evidence_path,*,candidate_context=False,candidate_prior=None):
    """Nominate an index when the first detector supplies no usable source.

    Keep its original labels/target flags. A model index is only a proposal;
    distinct identity, description, fresh independent source/destination
    grounding and the caller's later current-focus binding remain required.
    """
    if not needs_nomination(candidates,destination):
        return {'status':'unavailable','reason':'indexed_nomination_not_applicable'}
    context={'candidate_context':True,'candidate_prior':candidate_prior} if candidate_context else {}
    plan=select_roles(agent,backend,image,candidates,instruction+' Current destination hypothesis (unverified): '+destination+'.',**context)
    if plan.get('status')!='selected_hypothesis':
        return {'status':'unavailable','reason':'indexed_role_nomination_unavailable','role_review':plan}
    result=_finish_binding(agent,backend,image,candidates,instruction,destination,excluded,ground,evidence_path,plan,
                           description_class=re.findall(r'[a-z0-9]+',destination.lower())[-1])
    return {**result,'proposal_kind':'indexed_role_nomination',
            'initial_detector_selected_indices':[i for i,c in enumerate(candidates) if isinstance(c,dict) and c.get('is_target') is True],
            'initial_detector_flags_scope':'unchanged raw detector hypotheses; not treated as identity truth'}


def _finish_binding(agent,backend,image,candidates,instruction,destination,excluded,ground,evidence_path,plan,*,description_class=None):
    indices=[plan.get('source_index'),plan.get('destination_index')]
    if any(type(i) is not int or not 0<=i<len(candidates) for i in indices) or indices[0]==indices[1]:
        return {'status':'unavailable','reason':'invalid_role_indices','role_review':plan}
    src=candidates[plan['source_index']]['point_xy'];dst=candidates[plan['destination_index']]['point_xy']
    try:
        coords=[float(src[0]),float(src[1]),float(dst[0]),float(dst[1])]
        if not all(math.isfinite(x) for x in coords):raise ValueError('nonfinite')
        if math.dist(coords[:2],coords[2:])<=50.:return {'status':'unavailable','reason':'points_not_separated'}
    except (TypeError,ValueError,IndexError):return {'status':'unavailable','reason':'invalid_points'}
    identity=check_identity(agent,backend,marked(image,src),marked(image,dst),'source and destination',evidence_path)
    if identity.get('same_object') is not False:
        return {'status':'unavailable','reason':'distinct_identity_unconfirmed','identity':identity}
    stream=io.BytesIO();marked(image,src).save(stream,format='PNG');old=backend.PROMPT
    try:
        backend.PROMPT=PROMPT if description_class is None else NOMINATION_DESCRIPTION_PROMPT
        request={'task':instruction,'destination_hypothesis':destination,'scope':'visible source description; no identity truth'}
        if description_class is not None:request['expected_object_noun']=description_class
        result=agent(request,stream.getvalue(),'low')
    finally:backend.PROMPT=old
    d=result.get('output') if isinstance(result,dict) and result.get('status')=='ok' else None
    label=d.get('source_label') if isinstance(d,dict) else None
    if not distinctive(label,destination,excluded) or not isinstance(d.get('evidence'),str) or not d['evidence'].strip():
        return {'status':'unavailable','reason':'description_unconfirmed','description_review':result}
    source_ground=ground('Locate the single '+label+' in the current image. Mark none if unclear.')
    dest_ground=ground('Locate the single '+destination+' in the current image. Mark none if unclear.')
    if not unique_near(source_ground,src) or not unique_near(dest_ground,dst):
        return {'status':'unavailable','reason':'independent_grounding_disagreement','source_ground':source_ground,'destination_ground':dest_ground}
    return {'status':'selected_hypothesis','label':label.strip().lower(),'source_point_xy':src,'destination_point_xy':dst,
            'role_review':plan,'identity':identity,'description_review':result,'source_ground':source_ground,'destination_ground':dest_ground,
            'scope':'current-view multi-review hypothesis, not physical identity, contact or safety truth'}
