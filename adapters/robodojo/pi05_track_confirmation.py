"""One-budget current-frame semantic and visual track confirmation."""
import hashlib, io, time
from PIL import Image, ImageDraw
from pi05_v15_marks import PROMPT, validate

PROMPT_CONFIRM = PROMPT + '''\nThe bottom image is the PREVIOUS marked head observation; the upper panel is the CURRENT numbered proposal set. Select a current numbered mark only if it visibly marks the same physical object AND the same functional part as the previous crosshair. Return additional fields same_object and same_part, each true, false or null. If either is occluded or ambiguous use null, not a guess. Independently report the current phase and veto if not appropriate. Do not infer grasp or unseen motion.''' 

def confirm(agent, backend, request, panel_png, prior_image, marks, started, clock=time.monotonic):
    panel=Image.open(io.BytesIO(panel_png)).convert('RGB'); old=prior_image.convert('RGB')
    canvas=Image.new('RGB',(max(panel.width,old.width),panel.height+old.height+24),'black')
    canvas.paste(panel,(0,0));ImageDraw.Draw(canvas).text((4,panel.height+4),'PREVIOUS marked head',fill='white');canvas.paste(old,(0,panel.height+24))
    buf=io.BytesIO();canvas.save(buf,format='PNG');image=buf.getvalue()
    old_prompt=backend.PROMPT
    remaining=90-(clock()-started)
    if remaining<=0:
        return None,{'status':'unavailable','reason':'review_wall_deadline'}
    chain=agent; changed=[]
    while chain is not None:
        if hasattr(chain,'timeout'):
            changed.append((chain,chain.timeout));chain.timeout=min(chain.timeout,25.,remaining)
        chain=getattr(chain,'inner',None)
    try:
        backend.PROMPT=PROMPT_CONFIRM
        before=clock(); result=agent(request,image,'low'); elapsed=clock()-before
    finally:
        backend.PROMPT=old_prompt
        for obj,timeout in changed:obj.timeout=timeout
    usage=result.get('tokens') if isinstance(result,dict) else None
    valid_usage=isinstance(usage,dict) and all(type(usage.get(k)) is int and usage[k]>=0 for k in ('input_tokens','output_tokens'))
    output=result.get('output') if isinstance(result,dict) else None
    receipt={'status':'unavailable','same_object':None,'same_part':None,'panel_sha256':hashlib.sha256(image).hexdigest(),'elapsed_s':elapsed,'usage':usage,'reason':'invalid_or_unavailable_confirmation'}
    if not (isinstance(result,dict) and result.get('status')=='ok' and valid_usage and usage['input_tokens']<=120000 and usage['output_tokens']<=512 and elapsed<=25 and clock()-started<=90 and isinstance(output,dict)):
        return None,receipt
    flags={k:output.get(k) if type(output.get(k)) is bool else None for k in ('same_object','same_part')}
    semantic={k:v for k,v in output.items() if k not in flags}
    try: semantic=validate(semantic,request['proposal_set_ref'],marks)
    except ValueError:return None,receipt
    receipt.update(status='ok',reason='current_semantic_and_pair_review',**flags)
    return semantic,receipt
