"""One restricted codex-cli Terra call; no simulator access or native tools."""
import json,os,re,signal,subprocess,tempfile,time
from pathlib import Path
from .agent import PROMPT

DEFAULT_CODEX=Path(__file__).resolve().parents[1]/'.runtime/node_modules/@openai/codex-linux-x64/vendor/x86_64-unknown-linux-musl/bin/codex'
class TerraBackend:
 def __init__(self,binary=DEFAULT_CODEX,timeout=90,verify_version=True):self.binary=str(binary);self.timeout=timeout;self.verify_version=verify_version
 def __call__(self,request,overlay_png,effort):
  started=time.monotonic();result={'status':'error','output':None,'tokens':None}
  try:
   if effort not in ('low','medium'):raise ValueError('invalid effort')
   if self.verify_version and subprocess.check_output([self.binary,'--version'],text=True,timeout=5).strip()!='codex-cli 0.165.0':raise ValueError('unexpected codex version')
   with tempfile.TemporaryDirectory(prefix='memguide_cf_v1_') as td:
    image=Path(td)/'candidate.png';answer=Path(td)/'decision.json';image.write_bytes(overlay_png)
    prompt=PROMPT+json.dumps(request,separators=(',',':'),allow_nan=False)
    cmd=[self.binary,'--model',os.environ.get('MG_RUNTIME_MODEL','gpt-6.1-terra'),'-c','model_reasoning_effort='+effort,'exec','--skip-git-repo-check','--ignore-user-config','--ephemeral','--sandbox','read-only','--disable','shell_tool','--disable','unified_exec','--disable','code_mode_host','--disable','multi_agent','--disable','view_image','--disable','sleep_tool','--disable','image_generation','--disable','skill_search','--disable','skill_mcp_dependency_install','--disable','tool_suggest','-c','approval_policy=never','-c','web_search="disabled"','--json','-o',str(answer),'-C',td,prompt,'-i',str(image)]
    env=os.environ.copy()
    if os.environ.get('PREFLIGHT_HTTPS_PROXY'):
     env.update(HTTPS_PROXY=os.environ['PREFLIGHT_HTTPS_PROXY'],https_proxy=os.environ['PREFLIGHT_HTTPS_PROXY'])
    proc=subprocess.Popen(cmd,env=env,cwd=td,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
    try:stdout,stderr=proc.communicate(timeout=self.timeout)
    except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.communicate();result['status']='timeout';return result
    # Preserve a safe classification, not raw authentication text or tokens.
    lowered=(stdout+'\n'+stderr).lower()
    if any(x in lowered for x in ('invalidated oauth token','401 unauthorized','http 401','status 401','token_revoked')):
     result['error']='planner_auth_401';return result
    for line in stdout.splitlines():
     try:e=json.loads(line)
     except ValueError:continue
     if e.get('type')=='turn.completed':result['tokens']=e.get('usage')
     if e.get('type') in ('item.started','item.completed'):
      item=e.get('item',{});typ=item.get('type')
      if typ=='error' and item.get('message','').startswith('Code Mode is unavailable because code-mode host is disabled.'):continue
      if typ not in ('agent_message','reasoning'):raise ValueError('native tool use prohibited')
    if proc.returncode:raise ValueError('codex exit '+str(proc.returncode))
    raw=answer.read_text().strip();raw=re.sub(r'^```(?:json)?\s*|\s*```$','',raw,flags=re.I);result.update(status='ok',output=json.loads(raw))
  except (OSError,ValueError,TypeError,subprocess.SubprocessError) as e:result['error']=str(e)[:300]
  finally:result['latency_s']=round(time.monotonic()-started,3)
  return result
