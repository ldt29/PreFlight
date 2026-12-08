"""Episode-local intervention records; outcomes derive only from later observations."""
import copy,json,math

class InterventionMemory:
 def __init__(self):
  self.records=[];self.trust={};self._pending={}
 def record_execution(self,*,record_id,chunk,suggestion_type,suggestion,actual_action,before):
  if record_id in self._pending or any(r['id']==record_id for r in self.records):raise ValueError('duplicate intervention')
  if not isinstance(chunk,int) or isinstance(chunk,bool) or chunk<0 or not isinstance(suggestion_type,str) or not suggestion_type:raise ValueError('invalid intervention')
  if not isinstance(actual_action,list) or not actual_action:raise ValueError('actual executed action required')
  try:json.dumps({'suggestion':suggestion,'actual_action':actual_action,'before':before},allow_nan=False)
  except (TypeError,ValueError):raise ValueError('invalid execution record')
  if not isinstance(before,dict):raise ValueError('before observation required')
  record={'id':record_id,'chunk':chunk,'suggestion_type':suggestion_type,'suggestion':copy.deepcopy(suggestion),'actual_action':copy.deepcopy(actual_action),'before':copy.deepcopy(before),'outcome':None,'trust_update':None}
  self.records.append(record);self._pending[record_id]=record
 def observe_outcome(self,*,record_id,chunk,after,epsilon_m=0.002):
  r=self._pending.get(record_id)
  if r is None:raise ValueError('unknown or already scored intervention')
  if not isinstance(chunk,int) or isinstance(chunk,bool) or chunk<=r['chunk']:raise ValueError('outcome must be later observation')
  if not isinstance(after,dict) or not math.isfinite(epsilon_m) or epsilon_m<0:raise ValueError('invalid outcome')
  b=r['before'].get('ee_target_distance_m');a=after.get('ee_target_distance_m')
  def finite(x):return isinstance(x,(float,int)) and not isinstance(x,bool) and math.isfinite(x) and x>=0
  comparable=finite(b) and finite(a) and r['before'].get('target_id') is not None and r['before'].get('target_id')==after.get('target_id') and after.get('target_valid') is True
  change=float(b-a) if comparable else None
  effect='unknown' if change is None else ('toward' if change>epsilon_m else 'away' if change < -epsilon_m else 'no_progress')
  t=self.trust.setdefault(r['suggestion_type'],{'toward':0,'away':0,'no_progress':0,'unknown':0})
  t[effect]+=1
  r['outcome']={'observed_chunk':chunk,'distance_change_m':change,'effect':effect,'object_follows_ee':after.get('object_follows_ee'),'grasp_confirmed':after.get('grasp_confirmed'),'object_state_change':after.get('object_state_change'),'evidence':copy.deepcopy(after.get('evidence'))}
  r['trust_update']={'effect':effect,'counts':copy.deepcopy(t),'score':(1+t['toward'])/(2+t['toward']+t['away']+t['no_progress'])}
  del self._pending[record_id];return copy.deepcopy(r)
 def for_agent(self,limit=8):
  return {'records':copy.deepcopy(self.records[-limit:]),'trust':copy.deepcopy(self.trust)}
