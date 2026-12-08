"""Explicit constrained Codex visual-review fallback; no shell or simulator tools."""
import base64,json,os,subprocess,tempfile,pathlib,signal

def review_content(content,*,binary,timeout=120):
    if not isinstance(content,list) or not content:raise ValueError("invalid content")
    with tempfile.TemporaryDirectory(prefix="robotwin_review_") as td:
        pieces=[];images=[]
        for item in content:
            if item.get("type")=="input_text":pieces.append(item["text"])
            elif item.get("type")=="input_image":
                url=item.get("image_url","");prefix="data:image/jpeg;base64,"
                if not url.startswith(prefix):raise ValueError("invalid image encoding")
                raw=base64.b64decode(url[len(prefix):],validate=True);path=pathlib.Path(td)/("image_%02d.jpg"%len(images));path.write_bytes(raw);images.append(path)
                pieces.append("The next attached image is image %d in the supplied sequence."%len(images))
            else:raise ValueError("invalid content type")
        if not images:raise ValueError("no images")
        answer=pathlib.Path(td)/"answer.json"
        cmd=[str(binary),"--model",os.environ.get("MG_RUNTIME_MODEL","gpt-6.1-terra"),"-c","model_reasoning_effort=low","exec","--skip-git-repo-check","--ignore-user-config","--ephemeral","--sandbox","read-only","--disable","shell_tool","--disable","unified_exec","--disable","code_mode_host","--disable","multi_agent","--disable","view_image","--disable","sleep_tool","--disable","image_generation","--disable","skill_search","--disable","skill_mcp_dependency_install","--disable","tool_suggest","-c","approval_policy=never","-c","web_search=\"disabled\"","--json","-o",str(answer),"-C",td,"\n".join(pieces)]
        for image in images:cmd.extend(["-i",str(image)])
        env=os.environ.copy()
        if os.environ.get("PREFLIGHT_HTTPS_PROXY"):env.update(HTTPS_PROXY=os.environ["PREFLIGHT_HTTPS_PROXY"],https_proxy=os.environ["PREFLIGHT_HTTPS_PROXY"])
        proc=subprocess.Popen(cmd,env=env,cwd=td,stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,start_new_session=True)
        try:stdout,_=proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.communicate();raise TimeoutError("codex review timeout")
        if proc.returncode:raise RuntimeError("codex review failed")
        for line in stdout.splitlines():
            try:e=json.loads(line)
            except ValueError:continue
            if e.get("type") in ("item.started","item.completed"):
                item=e.get("item",{});typ=item.get("type")
                if typ=="error" and item.get("message","").startswith("Code Mode is unavailable because code-mode host is disabled."):continue
                if typ not in ("agent_message","reasoning"):raise ValueError("native tool use prohibited")
        return answer.read_text().strip()
