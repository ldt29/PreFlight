"""OpenAI-compatible model call; credentials stay in memory and TLS remains verified."""
import base64,json,os,re,subprocess,time
from cf_vendor.cf_v1 import backend as prompt_source

def parse_stream(body):
    events=[]
    for line in body.splitlines():
        if line.startswith('data:'):
            value=line[5:].strip()
            if value and value!='[DONE]':events.append(json.loads(value))
    done=[e for e in events if e.get('type')=='response.completed']
    if len(done)!=1 or done[0].get('response',{}).get('status')!='completed':
        raise ValueError('incomplete_response')
    raw=''.join(str(e.get('delta','')) for e in events if e.get('type')=='response.output_text.delta').strip()
    raw=re.sub(r'^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$','',raw,flags=re.I)
    try:
        value=json.loads(raw)
    except json.JSONDecodeError:
        # Some gateways wrap the single JSON object in prose or a code fence.
        # Accept exactly one complete top-level object; ambiguity stays an error.
        decoder=json.JSONDecoder();candidates=[]
        for match in re.finditer(r'(?<![\w])\{',raw):
            try:
                obj,end=decoder.raw_decode(raw,match.start())
            except json.JSONDecodeError:
                continue
            if isinstance(obj,dict):candidates.append((match.start(),end,obj))
        outer=[v for v in candidates if not any(a<v[0] and z>=v[1] for a,z,_ in candidates)]
        if len(outer)!=1:raise ValueError('ambiguous_or_invalid_json')
        start,end,value=outer[0]
        # A truncated enclosing object can otherwise masquerade as a complete nested object.
        if any(c in raw[:start]+raw[end:] for c in '{}'):
            raise ValueError('ambiguous_or_truncated_json')
    if not isinstance(value,dict):raise ValueError('output_not_object')
    return value,done[0].get('response',{}).get('usage')


def validate_output(request, output):
    if not isinstance(output,dict):return False
    if request.get('v14_call_kind')=='ranking':
        from pi05_v14_comparison import validate
        try:validate(output);return True
        except (ValueError,TypeError):return False
    if request.get('v14_call_kind')=='verification':
        return (output.get('verdict') in ('guided_better','native_preferred','equivalent','invalid','unavailable') and
                isinstance(output.get('observable_reason'),str) and bool(output['observable_reason'].strip()) and
                'target_identity_consistent' in output and
                (output['target_identity_consistent'] is None or type(output['target_identity_consistent']) is bool) and
                output.get('phase') in ('approach','grasp','place','unknown'))
    # Observation-only intentionally omits candidate_horizon; it still returns
    # the same review schema. Do not force that arm onto a different provider.
    is_control_review = (type(request.get('candidate_information_available')) is bool
                         and type(request.get('intervention_feedback_available')) is bool
                         and 'target_role' in request)
    if 'candidate_horizon' in request or is_control_review:
        required=('target_visible','target_point_on_target','intervene')
        if any(type(output.get(k)) is not bool for k in required):return False
        if output.get('arm') not in ('left','right','none'):return False
        strength=output.get('strength')
        if type(strength) not in (int,float) or strength not in (0,1,5):return False
        if any(not isinstance(output.get(k),str) or not output[k] for k in ('phase','reason','uncertainty','expected_effect','recheck')):return False
        visual=output.get('grasp_visual')
        keys=('key_visible','gripper_visible','key_moves_with_gripper','key_above_surface','drop_suspected')
        if not isinstance(visual,dict) or any(type(visual.get(k)) is not bool for k in keys):return False
        return isinstance(visual.get('visual_evidence'),str)
    if request.get('scope')=='image identity hypothesis; no task success or contact':
        same=output.get('same_object')
        return (same is None or type(same) is bool) and isinstance(output.get('evidence'),str) and isinstance(output.get('uncertainty'),str) and 'same_object' in output
    if request.get("scope")=="task semantic roles; no contact or task success":
        return set(output)=={"source_role","destination_role","multiple_sources","evidence"} and isinstance(output.get("evidence"),str)
    if request.get("scope")=="task role selection; no contact or task success":
        return all(k in output for k in ("source_index","destination_index","evidence")) and isinstance(output.get("evidence"),str)
    return False

class ApiBackend:
    def __init__(self,timeout=120,transport='direct_tls'):
        if transport not in ('registered_tunnel','direct_tls','forward_proxy'):
            raise ValueError('unsupported API transport')
        self.timeout=timeout;self.transport=transport
    def __call__(self,request,overlay_png,effort):
        started=time.monotonic();result={'status':'error','output':None,'tokens':None}
        try:
            if effort not in ('low','medium'):raise ValueError('invalid_effort')
            key=os.environ.get('OPENAI_API_KEY',os.environ.get('PREFLIGHT_API_KEY','')).strip()
            if not key or '\n' in key or '\r' in key:raise ValueError('missing_credential')
            api_url=os.environ.get('PREFLIGHT_API_URL','https://api.openai.com/v1/responses').strip()
            text=prompt_source.PROMPT+json.dumps(request,separators=(',',':'),allow_nan=False)
            payload={'model':os.environ.get('MG_RUNTIME_MODEL','gpt-4.1'),'input':[{'role':'user','content':[{'type':'input_text','text':text},{'type':'input_image','image_url':'data:image/png;base64,'+base64.b64encode(overlay_png).decode()}]}],'reasoning':{'effort':effort},'max_output_tokens':2048,'stream':True,'store':False}
            connect_to=os.environ.get('PREFLIGHT_CONNECT_TO','').strip()
            proxy_url=os.environ.get('PREFLIGHT_HTTP_PROXY','').strip()
            route=f'connect-to = {json.dumps(connect_to)}\n' if (self.transport=='registered_tunnel' and connect_to) else ''
            if self.transport=='forward_proxy' and proxy_url:route=f'proxy = {json.dumps(proxy_url)}\n'
            no_proxy='' if (self.transport=='forward_proxy' and proxy_url) else '*'
            config='url = '+json.dumps(api_url)+'\nnoproxy = '+json.dumps(no_proxy)+'\n'+route+'header = '+json.dumps('Authorization: Bearer '+key)+'\nheader = "Content-Type: application/json"\ndata-binary = "@-"\nmax-time = '+str(int(self.timeout))+'\nhttp1.1\nsilent\nwrite-out = "\\nHTTP_STATUS:%{http_code}"\n'
            rd,wr=os.pipe()
            try:
                os.write(wr,config.encode());os.close(wr);wr=-1
                proc=subprocess.run(['curl','--config',f'/dev/fd/{rd}'],input=json.dumps(payload),text=True,capture_output=True,timeout=self.timeout+5,pass_fds=(rd,))
            finally:
                os.close(rd)
                if wr>=0:os.close(wr)
            raw,sep,status=proc.stdout.rpartition('\nHTTP_STATUS:')
            if proc.returncode!=0 or not sep or status!='200':raise RuntimeError('transport_curl_%s_http_%s'%(proc.returncode,status if status.isdigit() else 'unknown'))
            output,usage=parse_stream(raw)
            result['tokens']=usage
            if not validate_output(request,output):raise ValueError('invalid_response_schema')
            result.update(status='ok',output=output,tokens=usage)
        except (ValueError,TypeError,OSError,RuntimeError,subprocess.SubprocessError) as exc:
            safe_reasons={'incomplete_response','ambiguous_or_invalid_json','ambiguous_or_truncated_json','output_not_object','invalid_response_schema','invalid_effort','missing_credential'}
            if isinstance(exc,RuntimeError) and re.fullmatch(r'transport_curl_[0-9]+_http_(?:[0-9]+|unknown)',str(exc)):
                result['error']=str(exc)
            elif isinstance(exc,ValueError) and str(exc) in safe_reasons:
                result['error']=str(exc)
            else:
                result['error']=type(exc).__name__
        finally:result['latency_s']=round(time.monotonic()-started,3)
        return result
