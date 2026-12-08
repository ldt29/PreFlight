"""Observable direct CLI invocation metadata; internal provider HTTP retries unknown."""
import os

class DirectCLI:
 def __init__(self,inner):self.inner=inner
 def __call__(self,request,image,effort):
  result=self.inner(request,image,effort)
  if not isinstance(result,dict):result={'status':'error','output':None,'tokens':None}
  attempt={'route':'codex_cli_direct','requested_model':os.environ.get('MG_RUNTIME_MODEL','gpt-6.1-terra'),
   'requested_effort':effort,'status':result.get('status'),'tokens':result.get('tokens'),
   'latency_s':result.get('latency_s'),'timeout_budget_s':getattr(self.inner,'timeout',None),
   'scope':'One restricted CLI invocation. Provider HTTP request/retry count is unobserved.'}
  return dict(result,provider_used='codex_cli_direct',fallback_used=False,
   requested_model=attempt['requested_model'],requested_effort=effort,route_attempts=[attempt],provider_http_attempts_known=False)
