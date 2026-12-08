"""Usage telemetry; optional public-input capture excludes backend headers/env.

Default behavior still logs no prompts/images. Explicit benchmark capture stores
exact policy-visible reviewer request/image and the prompt used by both routes.
"""
import time,re,json,hashlib
from pathlib import Path

class ReviewTelemetry:
 def __init__(self,inner,log,*,capture_dir=None,prompt_provider=None):
  self.inner=inner;self.log=log;self.capture_dir=Path(capture_dir) if capture_dir is not None else None;self.prompt_provider=prompt_provider;self.calls=0
  if self.capture_dir is not None:
   if not callable(prompt_provider):raise ValueError('explicit public prompt provider required')
   self.capture_dir.mkdir(exist_ok=False)
 def _capture(self,request,image,effort,ordinal):
  def reject_credentials(value):
   if isinstance(value,dict):
    if any(str(k).lower() in {'authorization','api_key','access_token','password','secret'} for k in value):raise ValueError('credential-shaped request is not public-input capture')
    for v in value.values():reject_credentials(v)
   elif isinstance(value,(list,tuple)):
    for v in value:reject_credentials(v)
  reject_credentials(request)
  prompt=self.prompt_provider()
  if not isinstance(prompt,str):raise ValueError('public prompt text required')
  request_bytes=json.dumps(request,separators=(',',':'),allow_nan=False).encode()
  prompt_bytes=prompt.encode();image_bytes=bytes(image)
  payloads={'request.json':request_bytes,'image.png':image_bytes,'prompt.txt':prompt_bytes,'wire_text.txt':prompt_bytes+request_bytes}
  result={'review_call_id':ordinal,'public_input_capture_valid':True,'public_input_refs':{}}
  for suffix,data in payloads.items():
   path=self.capture_dir/('call_%04d_'%ordinal+suffix)
   with path.open('xb') as f:f.write(data)
   result['public_input_refs'][suffix]={'path':str(path),'sha256':hashlib.sha256(data).hexdigest()}
  return result
 def __call__(self,request,image,effort):
  ordinal=self.calls;self.calls+=1;captured={}
  if self.capture_dir is not None:
   capture_start=time.monotonic()
   try:captured=self._capture(request,image,effort,ordinal)
   except Exception as exc:
    captured={'review_call_id':ordinal,'public_input_capture_valid':False,'capture_error_type':type(exc).__name__}
    self.log({'event':'review_input_capture_error',**captured})
   captured['input_capture_elapsed_s']=time.monotonic()-capture_start
  start=time.monotonic()
  try:
   result=self.inner(request,image,effort)
  except BaseException as exc:
   self.log({**captured,'event':'review_call','effort':effort,'status':'exception','error_type':type(exc).__name__,'elapsed_s':time.monotonic()-start})
   raise
  error_class='planner_auth_401' if isinstance(result,dict) and result.get('error')=='planner_auth_401' else None
  api_error=result.get('api_error') if isinstance(result,dict) else None
  safe_api_error=api_error if isinstance(api_error,str) and (re.fullmatch(r'transport_curl_[0-9]+_http_(?:[0-9]+|unknown)',api_error) or api_error in ('incomplete_response','ambiguous_or_invalid_json','ambiguous_or_truncated_json','output_not_object','invalid_response_schema','invalid_effort','missing_credential')) else ('unclassified' if api_error is not None else None)
  self.log({**captured,'event':'review_call','effort':effort,'status':result.get('status') if isinstance(result,dict) else 'invalid_result','error_class':error_class,'tokens':result.get('tokens') if isinstance(result,dict) else None,'elapsed_s':time.monotonic()-start,'requested_model':result.get('requested_model') if isinstance(result,dict) else None,'route_attempts':result.get('route_attempts') if isinstance(result,dict) else None,'provider_http_attempts_known':result.get('provider_http_attempts_known') if isinstance(result,dict) else None,'provider_used':result.get('provider_used') if isinstance(result,dict) else None,'fallback_used':result.get('fallback_used') if isinstance(result,dict) else None,'primary_error_class':safe_api_error,'primary_tokens':result.get('primary_tokens') if isinstance(result,dict) else None})
  return result
