"""Async adapter for GUIDE cf_v1 executor; GUIDE owns scheduling and execution."""
import copy,io,math
from concurrent.futures import ThreadPoolExecutor
from .agent import build_request,validate_decision

EVENT_MAP={'candidate_near_other_object':'wrong_object','no_progress':'no_progress','ineffective_or_harmful_intervention':'harmful_intervention','unconfirmed_grasp':'unconfirmed_grasp','phase_change':'phase_change','memory_conflict':'memory_conflict','drop':'drop','stale_target':'stale_target'}
class GuideAdapter:
 """One serial backend per episode; no feedback passed to candidate-only arm.

 GUIDE must add candidate_seed and confirmed_grasp to the submit payload; policy
 metadata is fixed at initialization. Output adapts point proposals to GUIDE's
 world-metre schema. Waypoint/direction proposals are declined until supported.
 """
 def __init__(self,backend,*,metadata,feedback_enabled,budget=12):
  if not 1<=budget<=12:raise ValueError('invalid budget')
  required=('policy_version','frame','normalization_id','chunk_duration_s')
  if any(k not in metadata for k in required) or metadata['frame']!='world':raise ValueError('world-frame candidate provenance required')
  self.backend=backend;self.metadata=copy.deepcopy(metadata);self.feedback_enabled=feedback_enabled;self.budget=budget;self.calls=0;self.pool=ThreadPoolExecutor(max_workers=1);self.future=None;self.closed=False
 def submit(self,payload,overlay=None):
  if self.closed or (self.future is not None and not self.future.done()):raise RuntimeError('agent unavailable or in flight')
  if self.calls>=self.budget:raise RuntimeError('episode budget exhausted')
  if overlay is None or not hasattr(overlay,'save'):raise ValueError('candidate overlay required')
  o=io.BytesIO();overlay.save(o,format='PNG');png=o.getvalue();data=copy.deepcopy(payload)
  if 'candidate_seed' not in data or not isinstance(data.get('candidate_summary'),dict):raise ValueError('candidate provenance and summary required')
  f=data['candidate_summary'];g=f.get('grasp') or {}
  candidate={'candidate_seed':data['candidate_seed'],'policy_version':self.metadata['policy_version'],'action_frame':self.metadata['frame'],'normalisation':self.metadata['normalization_id'],'chunk_duration_s':self.metadata['chunk_duration_s'],'candidate_endpoint_distance_m':f.get('target_distance_endpoint_m'),'candidate_direction_to_target':f.get('target_direction_cosine'),'nearest_other_object_approach':f.get('nearest_other_object'),'gripper_closed':g.get('closed'),'object_follows_ee':g.get('object_follow'),'grasp_confirmed':data.get('confirmed_grasp'),'progress_trend_m':f.get('progress_trend_m')}
  objects=[]
  for obj in data.get('memory_table',[]):
   objects.append({k:v for k,v in {'id':obj.get('object_id'),'label':obj.get('label'),'part':obj.get('part'),'center':obj.get('point_world_m'),'state':obj.get('state'),'confidence':obj.get('confidence'),'age':obj.get('age'),'source':obj.get('source'),'occluded':obj.get('occluded'),'conflict':obj.get('conflict'),'frame':obj.get('frame')}.items() if v is not None})
  events=[EVENT_MAP[x] for x in data.get('events',[]) if x in EVENT_MAP]
  if not self.feedback_enabled:events=[e for e in events if e not in ('ineffective_intervention','harmful_intervention')]
  feedback=data.get('intervention_log') if self.feedback_enabled else None
  req=build_request(instruction=data['instruction'],phase=data['phase'],candidate=candidate,objects=objects,events=events,feedback=feedback)
  def run():
   result=self.backend(req,png,'medium' if 'memory_conflict' in events else 'low')
   if result.get('status')!='ok':raise ValueError('agent '+str(result.get('status')))
   decision=validate_decision(result['output'],object_ids=[o['id'] for o in objects],valid_frames={'world'},grasp_confirmed=data.get('confirmed_grasp') is True)
   if decision['intervene']:
    s=decision['suggestion']
    if s['type']!='point':raise ValueError('GUIDE adapter supports point proposals only')
    decision['suggestion']={'type':'point','frame':'world','units':'m','point':s['values']}
    decision['strength']={'low':25.,'med':50.,'high':100.}[decision['strength']]
   return {'decision':decision,'tokens':result.get('tokens'),'latency_s':result.get('latency_s'),'input_summary':req}
  self.calls+=1;self.future=self.pool.submit(run);return self.future
 def close(self):self.closed=True;self.pool.shutdown(wait=False,cancel_futures=True)
