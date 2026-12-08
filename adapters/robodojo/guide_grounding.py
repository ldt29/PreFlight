"""Validate observation-only VLM point proposals before asking SAM2."""
import base64
import io
import json
import math
import re
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image


def parse_grounding(text, width, height, normalized=False):
    text=text.strip()
    if text.startswith('```'):
        text=re.sub(r'^```(?:json)?\s*','',text,flags=re.IGNORECASE);text=re.sub(r'\s*```$','',text)
    try:data=json.loads(text)
    except (ValueError,TypeError):return []
    entries=data.get('objects',[]) if isinstance(data,dict) else []
    if not isinstance(entries,list):return []
    out=[]
    for item in entries[:12]:
        if not isinstance(item,dict):continue
        label=item.get('label');point=item.get('point_xy');target=item.get('is_target',False)
        if not isinstance(label,str) or not label.strip() or len(label)>80 or not isinstance(target,bool):continue
        if not isinstance(point,list) or len(point)!=2 or any(isinstance(x,bool) or not isinstance(x,(float,int)) or not math.isfinite(x) for x in point):continue
        x,y=point
        xmax,ymax=(1000,1000) if normalized else (320,240)
        if not 0<=x<xmax or not 0<=y<ymax:continue
        out.append({'label':label.strip().lower(),'point_xy':[x*width/xmax,y*height/ymax],'is_target':target})
    return out


class Grounder:
    def __init__(self,session,client,instruction,url=None):
        self.client=client;self.instruction=instruction;self.url=url
        if url and not url.startswith(('http://127.0.0.1:','http://localhost:')):raise ValueError('grounding must be local')
        self.log=(session/'object_grounding.jsonl').open('x',encoding='utf-8')
    def __call__(self,rgb,step):
        image=Image.fromarray(np.asarray(rgb,dtype=np.uint8)).convert('RGB').resize((320,240))
        out=io.BytesIO();image.save(out,'JPEG',quality=75)
        payload={'image':base64.b64encode(out.getvalue()).decode('ascii'),'instruction':self.instruction}
        if self.url:
            request=Request(self.url.rstrip('/')+'/ground',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'},method='POST')
            with urlopen(request,timeout=120) as response:data=json.load(response)
            if data.get('coordinate_system')!='normalized_1000':raise ValueError('unknown coordinate system')
            text=data['text'];model=data['model'];normalized=True
        else:
            response=self.client.predict_action({'mas_ground':payload})
            if not response.get('ok'):raise RuntimeError('local VLA grounding failed')
            text=response['data']['grounding_text'];model='frozen StarVLA Qwen3-VL';normalized=False
        prompts=parse_grounding(text,rgb.shape[1],rgb.shape[0],normalized=normalized)
        self.log.write(json.dumps({'step':step,'model':model,'raw_text':text,
                                   'valid_prompts':prompts},allow_nan=False)+'\n');self.log.flush()
        return prompts
    def close(self):self.log.close()
