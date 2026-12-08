"""One API call, then one restricted CLI call on transport or schema failure."""
import time
class FallbackBackend:
    def __init__(self,primary,fallback):self.primary=primary;self.fallback=fallback
    def __call__(self,request,image,effort):
        start=time.monotonic();first=self.primary(request,image,effort)
        if isinstance(first,dict) and first.get('status')=='ok':
            return {**first,'provider_used':'openai_api','fallback_used':False,'primary_tokens':first.get('tokens')}
        error=first.get('error','unknown') if isinstance(first,dict) else 'invalid_backend_result'
        second=self.fallback(request,image,effort)
        if not isinstance(second,dict):second={'status':'error','output':None,'error':'invalid_fallback_result'}
        return {**second,'provider_used':'codex_cli','fallback_used':True,'api_error':error,'primary_tokens':first.get('tokens') if isinstance(first,dict) else None,'api_latency_s':first.get('latency_s') if isinstance(first,dict) else None,'total_latency_s':round(time.monotonic()-start,3)}
