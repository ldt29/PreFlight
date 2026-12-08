"""Episode pacing includes failed attempts; reserved verifier cannot be spent upstream."""
import math,time

class BudgetUnavailable(RuntimeError):pass

class Budget:
 def __init__(self,emit,clock=time.monotonic,verification_seconds=120.,verification_uses_model=True):
  self.clock=clock;self.deadline=None;self.verification_seconds=verification_seconds;self.verification_uses_model=verification_uses_model
  self.emit=emit;self.commands=0;self.calls=0;self.tools=0;self.reserved=False;self.tokens=0;self.unknown_usage=0
 def advance(self,commands):
  if type(commands) is not int or commands<self.commands:raise ValueError('monotone consumed-action counter required')
  self.commands=commands
 def begin(self,commands):
  self.advance(commands);self.deadline=self.clock()+350.
 def limit(self,verification=False,maximum=120.,overhead=5.):
  if self.deadline is None:return maximum
  remaining=self.deadline-self.clock()-overhead-(self.verification_seconds if self.reserved and not verification else 0.)
  return max(0.,min(maximum,remaining))
 def credits(self):return min(48,6+6*(self.commands//64))
 def available(self):return self.calls+int(self.reserved and self.verification_uses_model)<self.credits() and self.tokens<800000
 def reserve(self):
  if self.reserved:return False
  if self.verification_uses_model and not self.available():return False
  if not self.verification_uses_model and self.tools>=min(64,8+8*(self.commands//64)):return False
  if self.limit(maximum=self.verification_seconds+20.)<self.verification_seconds+20.:return False
  self.reserved=True;self.emit({'event':'v14_verification_reserved','calls':self.calls,'credits':self.credits()});return True
 def release(self):self.reserved=False
 def take(self,verification=False):
  if verification:
   if not self.reserved:return False
   self.reserved=False
  elif not self.available():return False
  if self.calls>=self.credits() or self.tokens>=800000:return False
  self.calls+=1;return True
 def tool(self,name):
  verification=name=='public_geometric_verifier'
  maximum=5. if verification else 180. if name=='static_assumed_empty_planner' else 50.
  limit=self.limit(verification=verification,maximum=maximum,overhead=1. if verification else 45. if name=='static_assumed_empty_planner' else 5.)
  if limit<(5. if name=='static_assumed_empty_planner' else maximum):raise BudgetUnavailable('chunk tool time budget unavailable')
  reserved_host=int(self.reserved and not self.verification_uses_model and not verification)
  if self.tools+reserved_host>=min(64,8+8*(self.commands//64)):
   self.emit({'event':'v14_tool_budget_exhausted','tool':name,'attempts':self.tools});raise BudgetUnavailable('paced tool budget exhausted')
  if verification and not self.verification_uses_model:self.reserved=False
  self.tools+=1;self.emit({'event':'v14_tool_attempt','tool':name,'attempt':self.tools,'timeout_budget_s':limit});return limit
 def usage(self,result):
  usage=result.get('tokens') if isinstance(result,dict) else None
  if not isinstance(usage,dict):self.unknown_usage+=1;return
  values=[usage.get('input_tokens',usage.get('prompt_tokens')),usage.get('output_tokens',usage.get('completion_tokens'))]
  if all(type(v) is int and v>=0 for v in values):self.tokens+=sum(values)
  else:self.unknown_usage+=1

class PacedReview:
 def __init__(self,inner,budget):self.inner=inner;self.budget=budget
 def __call__(self,request,image,effort):
  verification=request.get('v14_call_kind')=='verification'
  limit=self.budget.limit(verification)
  if limit<5. or not self.budget.take(verification):
   self.budget.emit({'event':'v14_call_budget_exhausted','kind':'verification' if verification else 'review','calls':self.budget.calls,'credits':self.budget.credits()})
   return {'status':'resource_unavailable','output':None,'tokens':None,'error':'paced_call_budget_exhausted'}
  current=self.inner;changed=[]
  while current is not None:
   if hasattr(current,'timeout'):
    changed.append((current,current.timeout));current.timeout=min(current.timeout,limit)
   current=getattr(current,'inner',None)
  try:result=self.inner(request,image,effort)
  finally:
   for obj,old in changed:obj.timeout=old
  self.budget.usage(result);return result

class PacedTools:
 def __init__(self,inner,budget):self.inner=inner;self.budget=budget
 def run(self,request):
  self.budget.tool(request.get('tool','unknown'));return self.inner.run(request)
 def __getattr__(self,name):return getattr(self.inner,name)

class ApproachLatch:
 """Observable phase hold and range dead band; never replaces execution guard."""
 def __init__(self):self.key=None;self.hold=0;self.active=False;self.last=None;self.observed_any=False
 def clear(self,reason):
  self.key=None;self.hold=0;self.active=False;self.last=None
  return {'active':False,'reason':reason,'hold':0}
 def update(self,*,key,observation_ref,phase,distance,initialize=False):
  first=not self.observed_any;self.observed_any=True
  if phase!='approach' or not math.isfinite(distance) or distance<=.027:return self.clear('phase_or_outer_boundary_handoff')
  if key!=self.key:self.clear('new_target');self.key=key
  if observation_ref==self.last:return {'active':self.active,'reason':'duplicate_observation_no_hold_credit','hold':self.hold}
  self.last=observation_ref
  if not self.active:
   if distance>.032:self.hold+=1
   else:self.hold=0
   self.active=self.hold>=2 or (initialize and first and self.hold==1)
  initialized=bool(initialize and first and self.active)
  return {'active':self.active,'reason':'initial_checked_approach' if initialized else ('observable_approach_held' if self.active else 'approach_hold_pending'),
   'initialized_from_first_approach':initialized,
   'hold':self.hold,'enter_distance_m':.032,'exit_distance_m':.027,'distance_m':distance,'key':key}
