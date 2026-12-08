"""Joint public-view contact grounding and camera evidence for DEV."""
import base64, io, json
from urllib.request import Request, build_opener, ProxyHandler
import numpy as np
from PIL import Image
from ray_consistency_dev import ray
from point_verify_dev import verify

CAMERAS=('head','left_wrist','right_wrist')
KEYS=('cam_high','cam_left_wrist','cam_right_wrist')

def capture(env, obs, folder):
    evidence={}
    for cam,key in zip(CAMERAS,KEYS):
        meta=env.get_camera_meta(cam)
        K=np.asarray(meta['intrinsic_K'],float); E=np.asarray(meta['extrinsic_cv'],float)
        scaled=K.copy(); scaled[0,:]*=320/meta['width']; scaled[1,:]*=240/meta['height']
        checks=[]
        for uv in ([160.,120.],[40.,40.],[280.,200.]):
            o,d=ray(uv,scaled,E); point=o+d; q=scaled@(E[:,:3]@point+E[:,3]); projected=q[:2]/q[2]
            checks.append({'pixel':uv,'origin_world':o.tolist(),'direction_world':d.tolist(),'reprojected_pixel':projected.tolist(),'error_px':float(np.linalg.norm(projected-uv)),'cv_depth':float((E[:,:3]@point+E[:,3])[2])})
        gl=np.asarray(meta['cam2world_gl'],float); expected=np.diag([1.,-1.,-1.,1.])@np.linalg.inv(gl); convention_error=float(np.max(np.abs(expected[:3,:]-E)))
        evidence[cam]={'cam2world_gl':gl.tolist(),'gl_to_cv_extrinsic_max_abs_error':convention_error,'width':int(meta['width']),'height':int(meta['height']),'intrinsic_K':K.tolist(),'scaled_K_320x240':scaled.tolist(),'extrinsic_cv_world_to_camera':E.tolist(),'checks':checks}
    (folder/'camera_metadata.json').write_text(json.dumps(evidence,indent=2))
    if any(c['gl_to_cv_extrinsic_max_abs_error']>1e-5 or max(x['error_px'] for x in c['checks'])>1e-6 or min(x['cv_depth'] for x in c['checks'])<=0 for c in evidence.values()): raise ValueError('camera convention or roundtrip failed')
    return evidence

def ground_views(env,obs,instruction,url,folder,metadata):
    images=[]
    for cam,key in zip(CAMERAS,KEYS):
        im=Image.fromarray(obs['observation.images.'+key]).convert('RGB').resize((320,240)); b=io.BytesIO(); im.save(b,format='JPEG',quality=85)
        images.append({'view_id':cam,'image':base64.b64encode(b.getvalue()).decode()})
    payload={'images':images,'instruction':instruction}
    (folder/'joint_request.json').write_text(json.dumps(payload))
    req=Request(url.rstrip('/')+'/joint',data=json.dumps(payload).encode(),headers={'Content-Type':'application/json'},method='POST')
    with build_opener(ProxyHandler({})).open(req,timeout=120) as response: result=json.load(response)
    (folder/'joint_response.json').write_text(json.dumps(result,indent=2))
    obj=json.loads(result['text'].strip().removeprefix('```json').removesuffix('```').strip())
    label=obj['object']; part=obj['contact_part']; items=obj['views']
    if not isinstance(label,str) or not label.strip() or not isinstance(part,str) or not part.strip() or not isinstance(items,list): raise ValueError('invalid correspondence')
    if len(items)!=3 or {v['view_id'] for v in items}!=set(CAMERAS): raise ValueError('invalid view IDs')
    rows=[]
    for v in items:
        cam=v['view_id']; row={'camera':cam,'label':label,'contact_part':part,'visibility':v['visibility'],'reason':'occluded_or_uncertain'}
        if v['visibility']=='visible':
            uv=np.asarray(v['point_xy'],float)
            if uv.shape!=(2,) or not np.isfinite(uv).all() or np.any(uv<0) or np.any(uv>1000): raise ValueError('invalid coordinates')
            uv=uv*np.array([.32,.24]); meta=metadata[cam]; o,d=ray(uv,meta['scaled_K_320x240'],meta['extrinsic_cv_world_to_camera'])
            image=Image.fromarray(obs['observation.images.'+KEYS[CAMERAS.index(cam)]])
            check=verify(image,uv,label,part,url,folder,'verify_'+cam)
            row['verification']=check
            if check['accepted']:
                row.update(point_xy=uv.tolist(),ray_origin=o.tolist(),ray_direction=d.tolist(),reason='independently_verified_visible_part')
            else:
                row.update(visibility='uncertain',reason=check['reason'],proposed_point_xy=uv.tolist())
        elif v['visibility'] not in ('occluded','uncertain'): raise ValueError('invalid visibility')
        rows.append(row)
    return None,rows
