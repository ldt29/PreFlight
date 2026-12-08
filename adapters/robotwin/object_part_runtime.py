"""Public RGB object/part grounding shared by the live runner and saved-frame replay."""
import base64, io, json
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
import numpy as np
from PIL import Image
from ray_consistency_dev import ray

CAMERAS = (('head','cam_high'), ('left_wrist','cam_left_wrist'), ('right_wrist','cam_right_wrist'))

def crop_box(mask, padding=.2):
    ys,xs=np.where(mask)
    if not len(xs): raise ValueError('empty mask')
    pad=max(3,int(max(xs.max()-xs.min(),ys.max()-ys.min())*padding))
    h,w=mask.shape
    return (max(0,int(xs.min())-pad),max(0,int(ys.min())-pad),min(w,int(xs.max())+pad+1),min(h,int(ys.max())+pad+1))

def map_point(xy,box,mask):
    p=np.asarray(xy,dtype=float)
    if p.shape!=(2,) or not np.isfinite(p).all() or (p<0).any() or (p>1000).any(): raise ValueError('invalid crop point')
    x=box[0]+p[0]*(box[2]-box[0])/1000; y=box[1]+p[1]*(box[3]-box[1])/1000
    if not (0<=x<mask.shape[1] and 0<=y<mask.shape[0] and mask[int(y),int(x)]): raise ValueError('point outside selected mask')
    return [float(x),float(y)]

def ground_views(env,obs,instruction,url,folder,metadata):
    images=[]
    for cam,key in CAMERAS:
        im=Image.fromarray(obs['observation.images.'+key]).convert('RGB').resize((320,240)); b=io.BytesIO(); im.save(b,format='PNG')
        images.append({'camera':cam,'image':base64.b64encode(b.getvalue()).decode()})
    payload={'instruction':instruction,'images':images,'output_dir':str(Path(folder).resolve()/'object_part')}
    (folder/'object_part_request.json').write_text(json.dumps(payload))
    req=Request(url.rstrip('/')+'/object_part',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'},method='POST')
    with build_opener(ProxyHandler({})).open(req,timeout=600) as response: result=json.load(response)
    (folder/'object_part_response.json').write_text(json.dumps(result,indent=2))
    rows=[]
    for item in result['views']:
        row={'camera':item['camera'],'label':result['object'],'contact_part':result['part'],'visibility':item['visibility'],'reason':item.get('reason')}
        if item['visibility']=='visible':
            mask=np.load(Path(payload['output_dir'])/item['mask_file'],allow_pickle=False)
            uv=map_point(item['crop_point'],item['crop_box'],mask)
            m=metadata[item['camera']]; o,d=ray(uv,m['scaled_K_320x240'],m['extrinsic_cv_world_to_camera'])
            row.update(point_xy=uv,ray_origin=o.tolist(),ray_direction=d.tolist(),reason='selected_mask_visible_part')
        rows.append(row)
    return None,rows
