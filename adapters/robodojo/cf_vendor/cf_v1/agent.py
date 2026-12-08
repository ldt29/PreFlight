"""cf_v1 asynchronous event agent; executor owns observations, action and safety."""
import copy,json,math
from concurrent.futures import ThreadPoolExecutor
from .feedback import InterventionMemory

PHASES={'unknown','approach','grasp','transport','place','done'}
EVENTS={'wrong_object','no_progress','ineffective_intervention','harmful_intervention','unconfirmed_grasp','phase_change','memory_conflict','drop','stale_target'}
FEATURES={'candidate_endpoint_distance_m','candidate_direction_to_target','nearest_other_object_approach','gripper_closed','object_follows_ee','grasp_confirmed','progress_trend_m','candidate_seed','policy_version','action_frame','normalisation','chunk_duration_s','inference_latency_s'}
FEEDBACK_EVENTS={'ineffective_intervention','harmful_intervention'}
PROMPT='''You are a selective supervisor for a frozen VLA, not the robot executor. The orange path in the head image is the UNEXECUTED candidate action; the red marker is the current target. It is a projection of a prediction, not a future observation. Use only the supplied policy-visible observations, target memory, candidate summary and (if present) observed intervention feedback. Never infer success or privileged state. Prefer no intervention when the candidate is already suitable or evidence is insufficient. No minimum intervention rate. Assess wrong-object approach, progress, memory conflicts and whether previous suggestions actually helped when history is available. On poor prior evidence reduce trust, try an alternative or pause. Grasp requires observable closure and object-follows-EE; if uncertain use phase unknown. Request place only after confirmed grasp; recheck on drop, stale target or conflict. Return exactly JSON with intervene boolean, reason string, phase (unknown|approach|grasp|transport|place|done), target {object_id,part,evidence}, suggestion {type:point|direction|waypoints,frame,units,values} or null, mode G1|G2|none, strength off|low|med|high, expected_effect string and recheck_condition string. Suggestions are proposals; host validates action space, frame, units, time and reachability. No invented evidence. Input: '''

def _clean(x):
 value=json.loads(json.dumps(x,allow_nan=False))
 def check(v):
  if isinstance(v,dict):
   for k,item in v.items():
    if k.lower() in {'success','eval_success','reward','ground_truth','gt','simulator_state','offline_reference'}:raise ValueError('privileged field prohibited')
    check(item)
  elif isinstance(v,list):
   for item in v:check(item)
 check(value);return value
def _short(x,name,limit=500):
 if not isinstance(x,str) or not x.strip() or len(x)>limit:raise ValueError('invalid '+name)
 return x

def validate_decision(data,*,object_ids,valid_frames,grasp_confirmed):
 if not isinstance(data,dict) or set(data)!={'intervene','reason','phase','target','suggestion','mode','strength','expected_effect','recheck_condition'}:raise ValueError('invalid decision fields')
 if not isinstance(data['intervene'],bool) or data['phase'] not in PHASES:raise ValueError('invalid decision/phase')
 for key in ('reason','expected_effect','recheck_condition'):_short(data[key],key)
 t=data['target']
 if not isinstance(t,dict) or set(t)!={'object_id','part','evidence'}:raise ValueError('invalid target')
 oid=t['object_id']
 if oid is None:
  if data['intervene']:raise ValueError('guidance requires known target')
 elif isinstance(oid,bool) or not isinstance(oid,(str,int)) or str(oid) not in {str(v) for v in object_ids}:raise ValueError('unknown target identity')
 _short(t['part'],'part',100);_short(t['evidence'],'evidence')
 if data['phase'] in ('transport','place') and grasp_confirmed is not True:raise ValueError('unconfirmed grasp cannot switch to place')
 if not data['intervene']:
  if data['mode']!='none' or data['strength']!='off' or data['suggestion'] is not None:raise ValueError('off must not propose guidance')
 else:
  if data['mode'] not in ('G1','G2') or data['strength'] not in ('low','med','high'):raise ValueError('invalid mode or tier')
  s=data['suggestion']
  if not isinstance(s,dict) or set(s)!={'type','frame','units','values'} or s['type'] not in ('point','direction','waypoints') or not isinstance(s['frame'],str) or s['frame'] not in valid_frames:raise ValueError('invalid suggestion')
  expected='unitless' if s['type']=='direction' else 'm'
  if s['units']!=expected:raise ValueError('invalid units')
  vals=s['values'];arr=vals if s['type']=='waypoints' else [vals]
  if not isinstance(arr,list) or not 1<=len(arr)<=5:raise ValueError('invalid trajectory')
  for p in arr:
   if not isinstance(p,list) or len(p)!=3 or any(isinstance(x,bool) or not isinstance(x,(int,float)) or not math.isfinite(x) for x in p):raise ValueError('invalid coordinates')
  if s['type']=='direction' and not .99<=sum(x*x for x in vals)**.5<=1.01:raise ValueError('direction must be unit length')
 return _clean(data)

def build_request(*,instruction,phase,candidate,objects,events,feedback=None):
 _short(instruction,'instruction',1500)
 if phase not in PHASES or not isinstance(candidate,dict) or not isinstance(objects,list):raise ValueError('invalid observation')
 if not set(events)<=EVENTS:raise ValueError('unknown event')
 # Strict allowlist: never copy success, reward, ground truth, simulator state.
 cand={k:_clean(v) for k,v in candidate.items() if k in FEATURES}
 if not {'candidate_seed','policy_version','action_frame','normalisation','chunk_duration_s'}<=cand.keys():raise ValueError('missing candidate provenance')
 mem=[]
 for o in objects:
  if not isinstance(o,dict) or o.get('id') is None:raise ValueError('invalid object')
  mem.append({k:_clean(o[k]) for k in ('id','label','part','center','size','state','confidence','age','source','occluded','conflict','frame') if k in o})
 request={'instruction':instruction,'phase':phase,'candidate':cand,'object_memory':mem,'events':list(events)}
 if feedback is not None:request['intervention_feedback']=_clean(feedback)
 return request

class CFAgent:
 def __init__(self,backend,*,feedback_enabled=True,k=4,budget=12):
  if not 1<=k<=100 or not 1<=budget<=12:raise ValueError('invalid call limits')
  self.backend=backend;self.feedback_enabled=feedback_enabled;self.k=k;self.budget=budget;self.calls=0;self.pool=ThreadPoolExecutor(max_workers=1);self.future=None;self.last_submit=-k;self.last_chunk=-1;self.pending=set();self.last_levels=set();self.intent=None;self.submitted_phase=None;self.memory=InterventionMemory() if feedback_enabled else None
 def step(self,*,chunk,instruction,phase,candidate,objects,events,head_overlay_png,valid_frames,grasp_confirmed):
  if not isinstance(chunk,int) or chunk<=self.last_chunk:raise ValueError('chunks must increase')
  self.last_chunk=chunk;events=set(events)
  if not events<=EVENTS:raise ValueError('invalid events')
  if not self.feedback_enabled:events-=FEEDBACK_EVENTS
  self.pending|=events-self.last_levels;self.last_levels=events
  # Revalidate cached intents every chunk; a drop or conflict never waits for LLM.
  if self.intent is not None:
   try:
    if events & {'drop','memory_conflict','stale_target'}:raise ValueError('current observation requires recheck')
    validate_decision(self.intent,object_ids=[o['id'] for o in objects],valid_frames=valid_frames,grasp_confirmed=grasp_confirmed)
   except (ValueError,KeyError):self.intent=None
  output={'intent':copy.deepcopy(self.intent),'call_started':False,'applied_decision':None,'status':'pending' if self.future else 'idle','reason':'reuse_last_intent' if self.intent else 'no_intent'}
  if self.future is not None and self.future.done():
   f=self.future;self.future=None
   r={}
   try:
    r=f.result()
    if r.get('status')!='ok':raise ValueError('agent '+str(r.get('status')))
    if self.submitted_phase!=phase or events & {'drop','memory_conflict','stale_target'}:raise ValueError('stale submission or current conflict')
    decision=validate_decision(r['output'],object_ids=[o['id'] for o in objects],valid_frames=valid_frames,grasp_confirmed=grasp_confirmed)
    self.intent=decision;output.update(intent=copy.deepcopy(decision),applied_decision=copy.deepcopy(decision),status='ok',reason='agent_decision',call_result=r)
   except Exception as exc:
    self.intent=None;output.update(intent=None,status='fallback',reason='invalid_or_failed_agent_call',error=str(exc)[:300],call_result=r)
  if self.future is None and self.calls<self.budget and (self.pending or chunk-self.last_submit>=self.k):
   if not isinstance(head_overlay_png,bytes) or not head_overlay_png.startswith(b'\x89PNG\r\n\x1a\n'):raise ValueError('head overlay PNG required')
   trig=sorted(self.pending);self.pending.clear();history=self.memory.for_agent() if self.memory is not None else None
   request=build_request(instruction=instruction,phase=phase,candidate=candidate,objects=objects,events=trig,feedback=history)
   self.submitted_phase=phase;self.future=self.pool.submit(self.backend,request,head_overlay_png,'medium' if 'memory_conflict' in trig else 'low');self.calls+=1;self.last_submit=chunk;output.update(call_started=True,call_number=self.calls,call_input=request,triggers=trig)
  output['calls']=self.calls;return output
 def close(self):self.pool.shutdown(wait=False,cancel_futures=True)
