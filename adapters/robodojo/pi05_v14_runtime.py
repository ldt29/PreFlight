"""Optional Dojo v1.4 mechanics, all qualification explicit and content-bound."""
import hashlib,json
from pathlib import Path
import numpy as np


def gate(path,digest):
 raw=Path(path).read_bytes()
 if hashlib.sha256(raw).hexdigest()!=digest:raise ValueError('comparison gate changed')
 result=json.loads(raw)
 if result.get('benchmark')!='dojo' or result.get('design')!='v1.4' or any(k in result for k in ('rows','objects','seed_summary','proxy_costs_m','keypoint_world_m')):raise ValueError('sanitized benchmark gate decision required; no per-case evaluator data')
 if result.get('comparison_enabled') is not (result.get('gate_state')=='pass'):raise ValueError('gate decision and mode disagree')
 if result.get('gate_state') not in ('pass','fail') or result.get('assigned',0)<30 or result.get('reference_qualified',0)<30:
  raise ValueError('completed preregistered comparison gate required; pending is not fallback authorization')
 return result['gate_state']=='pass'


def comparison(model,*,observation,noise,rng,candidate,physical,cal):
 import jax
 from pi05_native_output import decode_policy_actions
 from pi05_v14_comparison import native_four,panel,PROMPT,validate,rank_reference
 from pi05_rgbd_packet import array_ref
 from cf_vendor.cf_v1 import backend
 frames,refs,_,_=model._current_rgbd()
 key=jax.random.fold_in(jax.random.key(model.seed),model.chunk)
 def branch(b):
  branch_key=jax.random.fold_in(key,10000+b)
  return jax.random.normal(branch_key,candidate.shape),{'branch':b,'key_data':np.asarray(jax.random.key_data(branch_key)).tolist()}
 values,keys=native_four(candidate,enabled=True,sample=lambda n:model.policy._sample_actions(rng,observation,noise=n),noise_for=branch)
 decoded=np.stack([decode_policy_actions(model.policy,v,observation.state) for v in values])
 paths=np.stack([model._native_tcp_paths(p[:model.horizon],cal) for p in decoded])
 png,meta=panel(frames,refs,paths,label_seed=111700+model.chunk)
 request=dict(meta,v14_call_kind='ranking',task=model.raw['instruction'],sampling_keys=keys,
  public_history_hypothesis=model.previous if model.mode=='agent' else None,
  scope='Public current sensors and unexecuted native FK candidates. No evaluator target reference.')
 old=backend.PROMPT
 try:backend.PROMPT=PROMPT;reply=model.agent(request,png,'low')
 finally:backend.PROMPT=old
 record=dict(meta,review=reply,sampling_keys=keys,actual_samples=4,
  construction='selected-arm physical TCP rank-weighted top2 mean, weights2/3 and1/3',weights=[2/3,1/3],
  reference_window=[0,model.horizon-1],ranking_gate_ref=model.v14_gate_sha)
 archive=model.out/('v14_K4_%04d.npz'%model.chunk)
 with archive.open('xb') as f:np.savez_compressed(f,candidates=np.stack(values),physical=decoded,paths=paths)
 record['archive_ref']={'path':str(archive),'sha256':hashlib.sha256(archive.read_bytes()).hexdigest()}
 if reply.get('status')!='ok':return None,dict(record,reason='ranking_unavailable')
 try:d=validate(reply.get('output'))
 except (ValueError,TypeError):return None,dict(record,reason='ranking_schema_invalid')
 record.update(raw_ranking=d['ranking'],all_equivalent=d['all_equivalent'],reason_evidence=d['reason_evidence'],raw_confidence=d['confidence'])
 if d['all_equivalent']:return None,dict(record,reason='candidates_equivalent')
 if d['confidence']<.6 or d['phase']!='approach' or d['arm'] not in ('left','right'):
  return None,dict(record,reason='ranking_evidence_unqualified')
 reference=rank_reference(paths,d,meta['display_mapping'],d['arm'])
 return reference,dict(record,reason='rank_reference_proposed',arm=d['arm'])
