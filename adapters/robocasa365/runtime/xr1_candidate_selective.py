"""Development-only candidate progress check, not a physical execution oracle."""
import numpy as np

def assess(context,candidate,ee,decision):
 if not isinstance(context,dict) or context.get('mode')!='G1' or (context.get('entry') or {}).get('id')!='grasp_object':return {'status':'not_applicable','skip':False}
 d=(decision or {}).get('candidate_assessment') or {}
 if d.get('direction')!='toward':return {'status':'model_not_toward','skip':False}
 try:
  c=np.asarray(candidate,float);x=np.asarray(ee,float);target=np.asarray(context['entry']['center'],float)+[0.,0.,.08]
  if c.shape!=(16,12) or x.shape!=(3,) or target.shape!=(3,) or not all(np.isfinite(v).all() for v in (c,x,target)):raise ValueError('invalid geometry')
  path=x+np.cumsum(np.clip(c[:,:3],-1,1),axis=0)*(.05*.22019056029085984)
  distances=np.linalg.norm(path-target,axis=1)
  before=float(np.linalg.norm(x-target));progress=before-float(distances[-1])
  # Require progress throughout the native 16-step candidate, not merely
  # an endpoint displacement large enough to cross an absolute threshold.
  samples=distances[[3,7,11,15]]
  worst_retreat=float(np.max(np.diff(np.r_[before,samples])))
  skip=progress>.001 and worst_retreat<=.002
  return {'status':'nominal_path_estimate','skip':bool(skip),'nominal_progress_m':progress,'sampled_distances_m':samples.tolist(),'worst_quarter_retreat_m':worst_retreat,'scope':'candidate proxy and model visual assessment; target identity and execution uncertain'}
 except (ValueError,TypeError,KeyError,IndexError):return {'status':'invalid_geometry','skip':False}
