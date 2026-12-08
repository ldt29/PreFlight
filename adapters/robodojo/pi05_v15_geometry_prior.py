"""OFFLINE ONLY: geometry-ranked current mark context; no semantic/private labels."""
import copy,json,os
from pathlib import Path
import numpy as np
from pi05_v15_marks import PROMPT as BASE_PROMPT,CurrentFilter,validate

PROMPT=BASE_PROMPT+'''
If host_native_endpoint_proximity_order is supplied, geometry has already sorted
currently RGB-D-supported mask points from nearest to farthest native C0 endpoint.
Use the images to identify the nearest TASK-VALID approach object/part in that
ordering. Ignore robot/table/irrelevant masks semantically. Choose a supported
functional-surface mark on that object, rather than a different task-valid object.
The ordering is geometry-only context, not proof of identity, part, grasp, future
motion or adequacy. Do not judge metric alignment or output geometry. Matching
the native approach object alone is not a veto. If this context is withheld, use
only the observed task/phase; do not infer an unseen candidate.'''


def decorate(request,frames,proposal,paths):
    result=copy.deepcopy(request)
    if not result.get('candidate_information_available'):return result,{'status':'candidate_context_withheld'}
    paths=np.asarray(paths,float)
    if paths.ndim!=3 or paths.shape[1:]!=(2,3) or not np.isfinite(paths).all():raise ValueError('current native candidate paths required')
    rows=[]
    for mark in proposal['marks']:
        row={'mark_id':mark['mark_id'],'source_observation_ref':proposal['observation_ref']}
        try:
            point,record=CurrentFilter().update(frames,mark,semantic_identity='public proposal geometry only',frame_ref='current_native_world',observation_ref=proposal['observation_ref'])
            row.update(status='current_geometry_supported',native_endpoint_distance_m=float(np.linalg.norm(paths[-1]-point,axis=1).min()),geometry=record)
        except ValueError as exc:row.update(status='unsupported_current_geometry',reason=str(exc))
        rows.append(row)
    ordered=sorted([r for r in rows if r['status']=='current_geometry_supported'],key=lambda r:(r['native_endpoint_distance_m'],r['mark_id']))
    result['host_native_endpoint_proximity_order']=[r['mark_id'] for r in ordered]
    result['host_geometry_prior_scope']='Host geometry-only ordering of fresh multiview-supported mask points to either nominal native C0 endpoint. Not semantic identity, task relevance, contact or future motion proof; perform semantic selection from current images.'
    return result,{'status':'public_current_geometry_order','rows':rows,'source_observation_ref':proposal['observation_ref']}


def choose(root,codex):
    from cf_vendor.cf_v1 import backend
    from pi05_v14_backend import DirectCLI
    from pi05_v15_offline import frames,write,sha
    protocol=json.loads((root/'PROTOCOL.json').read_text());parent=Path(protocol['source_parent']);os.environ['MG_RUNTIME_MODEL']=protocol['model'];backend.PROMPT=PROMPT
    reviewer=DirectCLI(backend.TerraBackend(binary=codex,timeout=120));manifest=json.loads((root/'PUBLIC_MANIFEST.json').read_text());rows=[]
    for case in manifest['cases']:
        folder=Path(case['folder']);p=json.loads((folder/'proposal.json').read_text());original=parent/'public'/case['case_id']/'request.json'
        if sha(original)!=protocol['parent_requests_sha256'][case['case_id']]:raise ValueError('registered base request changed')
        with np.load(folder/'proposal_masks.npz',allow_pickle=False) as z:
            for mark in p['marks']:mark['mask']=z[mark['mark_id']].copy()
        with np.load(folder/'capture.npz',allow_pickle=False) as z:paths=z['candidate_world'].copy()
        request,context=decorate(json.loads(original.read_text()),frames(folder),p,paths)
        write(folder/'geometry_prior.json',context);write(folder/'request.json',request);(folder/'prompt.txt').open('x').write(PROMPT)
        result=reviewer(request,(folder/'marks.png').read_bytes(),'low')
        try:validate(result.get('output'),p['proposal_set_ref'],p['marks']);valid=result['status']=='ok'
        except ValueError as exc:valid=False;result['schema_error']=str(exc)
        row={'case_id':case['case_id'],'valid_schema':valid,'result':result};write(folder/'CHOICE_RESULT.json',row);rows.append(row)
        print(json.dumps({'case_id':case['case_id'],'status':result['status'],'valid_schema':valid}),flush=True)
    write(root/'CHOICES_COMPLETE.json',{'cases':rows,'attempted_calls':len(rows),'environment_actions':0,'seals':{r['case_id']:sha(Path(c['folder'])/'CHOICE_RESULT.json') for r,c in zip(rows,manifest['cases'])}})
