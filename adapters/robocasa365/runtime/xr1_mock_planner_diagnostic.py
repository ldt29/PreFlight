"""Diagnostic-only unavailable planner: never emits targets or guidance."""
from planner import PlannerInfrastructureFailure

class MockUnavailablePlanner:
 def __init__(self):self.attempt_count=0;self.max_calls=128;self.initialized=False
 def initialize(self,directory):self.initialized=True
 def call(self,*args):
  if not self.initialized:raise RuntimeError('diagnostic planner not initialized')
  self.attempt_count+=1
  raise PlannerInfrastructureFailure('diagnostic mock planner deliberately unavailable')
 def close(self):pass

class MockFeedbackMemory:
 """Diagnostic placeholder; records no candidate or intervention history."""
 def __init__(self):self.pending=False;self.records=[]
 def begin(self,**kwargs):
  if self.pending:raise ValueError('pending feedback')
  self.pending=True
 def observe(self,**kwargs):
  if not self.pending:raise ValueError('missing feedback')
  self.records.append({'diagnostic_mock_feedback':True,'guide':{'active':False}});self.pending=False
 def snapshot(self):return [dict(r) for r in self.records]
 def latest(self):return dict(self.records[-1])

def no_decision(agent,obs,step,commanded_closed,candidate=None,candidate_seed=None):
 """Suppress local decision processing in the mock-planner diagnostic only."""
 import json
 from core import CAMERAS
 from xr1_view_quality import inspect_views
 quality=inspect_views({side:obs[CAMERAS[side]] for side in ('left','right','wrist') if CAMERAS[side] in obs})
 admission='diagnostic_no_decision' if quality['ok'] else 'observation_quality_rejected'
 agent.last_decision={'model_call':False,'decision':None,'admission':admission,'candidate_check':{'status':'disabled','skip':False},'error':None,'view_quality':quality}
 with (agent.directory/'decisions.jsonl').open('a') as f:f.write(json.dumps({'step':step,**agent.last_decision})+'\n')
 return None
