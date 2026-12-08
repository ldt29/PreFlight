"""Optional visual identity hypothesis for large target jumps; never ground truth."""
import hashlib,io
from pathlib import Path
from PIL import Image, ImageDraw

PROMPT=('Compare two head RGB observations from a simulated robot episode. '
        'Earlier is left, current is right. Crosshairs mark proposed target points and are not ground truth. '
        'Do the crosshairs visibly mark the same physical requested object? Account for camera motion, '
        'occlusion and unseen actions. Return JSON only with same_object true, false, or null; '
        'evidence and uncertainty must be strings. If identity is uncertain use null. '
        'Never infer contact or task success. Request: ')

def marked(image,point):
    out=image.convert('RGB').copy(); x,y=map(float,point); d=ImageDraw.Draw(out)
    d.line((x-9,y,x+9,y),fill='black',width=5); d.line((x,y-9,x,y+9),fill='black',width=5)
    d.line((x-9,y,x+9,y),fill='white',width=1); d.line((x,y-9,x,y+9),fill='white',width=1)
    return out

def check_identity(agent,backend,prior,current,role,evidence_path=None,*,prior_wrists=None,current_wrists=None, require_same_part=False):
    if prior is None: return {'status':'unavailable','same_object':None}
    prior=prior.convert('RGB'); current=current.convert('RGB')
    contexts=[]
    for side in ('left','right'):
        if not isinstance(prior_wrists,dict) or not isinstance(current_wrists,dict) or side not in prior_wrists or side not in current_wrists:continue
        try:
            before=Image.fromarray(prior_wrists[side]).convert('RGB');after=Image.fromarray(current_wrists[side]).convert('RGB')
        except (TypeError,ValueError,AttributeError):continue
        contexts.append((side,before,after))
    width=prior.width+current.width;height=max(prior.height,current.height)
    canvas=Image.new('RGB',(width,height*(1+len(contexts))),(0,0,0));canvas.paste(prior,(0,0));canvas.paste(current,(prior.width,0))
    for row,(side,before,after) in enumerate(contexts,1):
        canvas.paste(before.resize(prior.size),(0,row*height));canvas.paste(after.resize(current.size),(prior.width,row*height))
        draw=ImageDraw.Draw(canvas);draw.text((4,row*height+4),side+' wrist earlier',fill='white',stroke_width=2,stroke_fill='black');draw.text((prior.width+4,row*height+4),side+' wrist current',fill='white',stroke_width=2,stroke_fill='black')
    f=io.BytesIO();canvas.save(f,format='PNG')
    pair=f.getvalue()
    evidence={'prior_rgb_sha256':hashlib.sha256(prior.tobytes()).hexdigest(),'current_rgb_sha256':hashlib.sha256(current.tobytes()).hexdigest(),'pair_png_sha256':hashlib.sha256(pair).hexdigest(),'wrist_context_sides':[x[0] for x in contexts],'scope':'model input provenance only; identity is a hypothesis'}
    if evidence_path is not None:
        with Path(evidence_path).open('xb') as out: out.write(pair)
    old=backend.PROMPT
    try:
        backend.PROMPT=PROMPT
        if require_same_part:
            backend.PROMPT += (' Also determine whether both crosshairs visibly mark the same functional part of that object, not merely the same object. Return same_part true, false, or null. If the part is occluded, ambiguous, or its correspondence cannot be seen, use null. ')
        if contexts:
            backend.PROMPT += (' The top row contains the marked head views; lower labeled rows contain earlier and current wrist views from the same respective observations. Wrist images are unmarked context, not proof of correspondence. Use them only if the same marked physical object can be identified in the views; if occluded or ambiguous, return null. Do not infer unseen motion, contact, or grasp. ')
        result=agent({'target_role':role,'scope':'image identity hypothesis; no task success or contact'},pair,'medium')
    finally: backend.PROMPT=old
    output=result.get('output') if isinstance(result,dict) and result.get('status')=='ok' else None
    same=output.get('same_object') if isinstance(output,dict) and type(output.get('same_object')) is bool else None
    part=output.get('same_part') if isinstance(output,dict) and type(output.get('same_part')) is bool else None
    return {'status':result.get('status','error') if isinstance(result,dict) else 'error','same_object':same,'same_part':part,'result':result,'evidence':evidence}
