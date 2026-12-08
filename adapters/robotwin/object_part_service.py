"""Local frozen SAM and Qwen service; saves all perception evidence per request."""
import argparse,base64,io,json,sys,time
from http.server import HTTPServer,BaseHTTPRequestHandler
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
import torch
from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
from tools3d import Models
from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
from object_part_runtime import crop_box,map_point

def parse(s):
    return json.loads(s.strip().removeprefix('```json').removesuffix('```').strip())

def serve(checkpoint,port):
    model=Qwen3VLForConditionalGeneration.from_pretrained(checkpoint,dtype=torch.bfloat16,device_map='cuda:0',local_files_only=True).eval()
    processor=AutoProcessor.from_pretrained(checkpoint,local_files_only=True)
    generator=SAM2AutomaticMaskGenerator(Models().sam().model,points_per_side=16,pred_iou_thresh=.7,stability_score_thresh=.8,crop_n_layers=0,min_mask_region_area=80)
    def ask(images,prompt,path,max_tokens=256):
        start=time.time(); content=[{'type':'image','image':i} for i in images]+[{'type':'text','text':prompt}]
        inputs=processor.apply_chat_template([{'role':'user','content':content}],tokenize=True,padding=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda:0')
        with torch.inference_mode(): tokens=model.generate(**inputs,max_new_tokens=max_tokens,do_sample=False)
        result={'prompt':prompt,'text':processor.batch_decode(tokens[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)[0],'input_tokens':int(inputs['input_ids'].shape[1]),'output_tokens':int(tokens.shape[1]-inputs['input_ids'].shape[1]),'elapsed_s':time.time()-start}
        path.write_text(json.dumps(result,indent=2));return parse(result['text'])
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                if self.path!='/object_part': raise ValueError('path')
                n=int(self.headers['Content-Length']);
                if not 0<n<4000000: raise ValueError('size')
                req=json.loads(self.rfile.read(n)); out=Path(req['output_dir']);out.mkdir(parents=True,exist_ok=False)
                (out/'request.json').write_text(json.dumps(req))
                images=[(v['camera'],Image.open(io.BytesIO(base64.b64decode(v['image'],validate=True))).convert('RGB')) for v in req['images']]
                if len(images)!=3 or {x[0] for x in images}!={'head','left_wrist','right_wrist'} or any(im.size!=(320,240) for _,im in images): raise ValueError('images')
                instruction=req['instruction']
                query=ask([images[0][1]],'Given the task instruction, identify the object to manipulate and a specific visible surface or part ON THAT OBJECT that can serve as a corresponding point across views. The robot arm, hand, gripper and destination are not parts of the target object. If no part is named, choose a distinctive visible part of the object; if unclear, return nulls. Return only JSON {"object":string or null,"part":string or null}. Task: '+instruction,out/'query.json')
                label=query['object'];part=query['part']
                if not isinstance(label,str) or not label.strip() or not isinstance(part,str) or not part.strip(): raise ValueError('ambiguous instruction')
                views=[]
                for camera,image in images:
                    row={'camera':camera,'visibility':'uncertain'};views.append(row);arr=np.asarray(image);image.save(out/(camera+'_scene.png'));start=time.time()
                    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16): masks=generator.generate(arr)
                    masks=sorted((m for m in masks if 100<=m['area']<=arr.shape[0]*arr.shape[1]*.35),key=lambda m:-m['area'])[:32]
                    proposals=[]; panels=[]
                    for i,m in enumerate(masks):
                        mask=m['segmentation'];np.save(out/f'{camera}_{i:02}.npy',mask);box=crop_box(mask);cut=arr.copy();cut[~mask]=(cut[~mask]*.3+170*.7).astype(np.uint8);im=Image.fromarray(cut).crop(box);im.thumbnail((210,180));panel=Image.new('RGB',(240,220),'white');panel.paste(im,((240-im.width)//2,32+(180-im.height)//2));ImageDraw.Draw(panel).text((6,4),f'ID {i}',font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf',22),fill='black');panels.append(panel)
                        proposals.append({'id':i,'area':int(m['area']),'bbox':list(map(float,m['bbox'])),'predicted_iou':float(m['predicted_iou']),'stability_score':float(m['stability_score'])})
                    (out/(camera+'_proposals.json')).write_text(json.dumps({'proposals':proposals,'elapsed_s':time.time()-start},indent=2))
                    if not panels: row['reason']='no_masks';continue
                    sheet=Image.new('RGB',(960,((len(panels)+3)//4)*220),'white')
                    for i,p in enumerate(panels):sheet.paste(p,((i%4)*240,(i//4)*220))
                    sheet.save(out/(camera+'_proposals.png'))
                    try: choice=ask([image,sheet],'First image is the full scene. Second image shows numbered enlarged crops of candidate regions; non-region pixels are washed out. Select the single ID whose undimmed region contains the whole target object, not partial objects or background. If uncertain or absent, return null. Target object: '+label+'. Task: '+instruction+'. Return only JSON {"selected_id":integer or null,"confidence":"high|medium|low","visual_evidence":string,"reason":string}.',out/(camera+'_selection.json'))
                    except (ValueError,KeyError,TypeError) as exc:
                        row['reason']='invalid_selection_response';row['error']=type(exc).__name__+': '+str(exc);continue
                    i=choice.get('selected_id')
                    if type(i)!=int or not 0<=i<len(masks) or choice.get('confidence')!='high':row['reason']='uncertain_identity';continue
                    mask=masks[i]['segmentation'];box=crop_box(mask);crop=image.crop(box).resize((512,512));crop.save(out/(camera+'_part_crop.png'))
                    try: response=ask([crop],'The crop shows the selected object '+label+'. Locate the same specific visible part: '+part+'. Task: '+instruction+'. If the part is not clearly visible, abstain. Return only JSON {"visibility":"visible|uncertain","point_xy":[x,y] or null,"reason":string}. Coordinates normalized 0 to 1000 across this crop.',out/(camera+'_part.json'),192)
                    except (ValueError,KeyError,TypeError) as exc:
                        row['reason']='invalid_part_response';row['error']=type(exc).__name__+': '+str(exc);continue
                    if response.get('visibility')!='visible':row['reason']='part_not_visible';continue
                    try:map_point(response['point_xy'],box,mask)
                    except (ValueError,TypeError,KeyError):row['reason']='part_off_mask';continue
                    row.update(visibility='visible',selected_id=i,mask_file=f'{camera}_{i:02}.npy',crop_box=box,crop_point=response['point_xy'],reason='visible_on_mask')
                result={'object':label,'part':part,'views':views};(out/'response.json').write_text(json.dumps(result,indent=2));body=json.dumps(result).encode();self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except Exception as exc:
                import traceback
                traceback.print_exc()
                self.send_error(500,explain=type(exc).__name__+': '+str(exc))
    HTTPServer(('127.0.0.1',port),Handler).serve_forever()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--port',type=int,required=True);a=p.parse_args();serve(a.checkpoint,a.port)
