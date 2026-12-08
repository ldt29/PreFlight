"""Independent per-view image verification; all failures reject the proposed ray."""
import base64, io, json, time
from urllib.request import Request, build_opener, ProxyHandler
from PIL import Image, ImageDraw

def verify(image, xy, identity, part, url, folder, name):
    folder.mkdir(parents=True,exist_ok=True)
    im=image.convert('RGB').resize((320,240)); x,y=map(float,xy)
    # Use an open ring and short separated lines so the pixel remains visible.
    marked=im.copy(); d=ImageDraw.Draw(marked); x=int(round(x)); y=int(round(y))
    d.ellipse((x-5,y-5,x+5,y+5),outline='red',width=2)
    for line in ((x-12,y,x-7,y),(x+7,y,x+12,y),(x,y-12,x,y-7),(x,y+7,x,y+12)): d.line(line,fill='red',width=2)
    crop=marked.crop((x-40,y-40,x+40,y+40)).resize((320,320),Image.Resampling.NEAREST)
    marked.save(folder/(name+'_marked.png')); crop.save(folder/(name+'_crop.png'))
    def enc(i):
        b=io.BytesIO(); i.save(b,format='PNG'); return base64.b64encode(b.getvalue()).decode()
    payload={'image':enc(marked),'crop':enc(crop),'object':identity,'contact_part':part}
    (folder/(name+'_request.json')).write_text(json.dumps(payload))
    start=time.monotonic(); record={'accepted':False,'reason':'verification_error'}
    try:
        req=Request(url.rstrip('/')+'/verify',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'},method='POST')
        with build_opener(ProxyHandler({})).open(req,timeout=120) as response: raw=json.load(response)
        record['response']=raw
        obj=json.loads(raw['text'].strip().removeprefix('```json').removesuffix('```').strip())
        if set(obj)!={'verdict','visible_object','visible_part','reason'} or obj['verdict'] not in ('yes','no','uncertain') or any(not isinstance(obj[k],str) or not obj[k].strip() for k in ('visible_object','visible_part','reason')): raise ValueError('invalid verification schema')
        record.update(accepted=obj['verdict']=='yes',reason='verified_visible_part' if obj['verdict']=='yes' else 'verifier_'+obj['verdict'],parsed=obj)
    except Exception as exc: record['error']=type(exc).__name__+': '+str(exc)
    record['latency_s']=time.monotonic()-start
    (folder/(name+'_response.json')).write_text(json.dumps(record,indent=2))
    return record
