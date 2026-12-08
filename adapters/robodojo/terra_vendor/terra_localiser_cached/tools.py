"""Observation-only, explicit tool surface for Terra. No simulator/ref file access."""
import base64, io, json, math, os, sys, time
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
import numpy as np
from PIL import Image, ImageDraw

TOOLS = Path(__file__).resolve().parents[1]
GUIDE = TOOLS.parent
sys.path[:0] = [str(TOOLS), str(GUIDE)]
from target_v2 import backproject
from guide_targets_v1 import triangulate
from guide_grounding import parse_grounding
from rgb_metric_scale import stereo_matches, correction


def _json(x):
    return json.loads(json.dumps(x, allow_nan=False))

def _post(url, path, body, timeout=50):
    if not (url.startswith('http://127.0.0.1:') or url.startswith('http://localhost:')): raise ValueError('local service required')
    req=Request(url.rstrip('/')+path,data=json.dumps(body).encode(),headers={'Content-Type':'application/json'},method='POST')
    with build_opener(ProxyHandler({})).open(req,timeout=timeout) as response:return json.load(response)

def _image_data(im, size=None):
    if size: im=im.resize(size)
    f=io.BytesIO();im.save(f,format='PNG');return base64.b64encode(f.getvalue()).decode()

class ObservationTools:
    """Callbacks operate on caller-supplied RGB, calibration, and object memory only.

    E is OpenCV reference-to-camera; base_from_reference is mandatory. Tool
    products get opaque IDs. Final points must refer to an actual geometry tool
    result, preventing model-invented coordinates from silently being executed.
    """
    def __init__(self, views, memory, base_from_reference, *, ground_url, perception_url, phase_cache=None):
        self.views={};self.memory=_json(memory);self.outputs={};self.counter=0
        self.ground_url=ground_url;self.perception_url=perception_url;self.phase_cache=phase_cache
        self.base=np.asarray(base_from_reference,float)
        if self.base.shape!=(4,4) or not np.isfinite(self.base).all() or not np.allclose(self.base[3],[0,0,0,1]):raise ValueError('explicit base transform required')
        for name,v in views.items():
            im=v['rgb'] if isinstance(v['rgb'],Image.Image) else Image.fromarray(np.asarray(v['rgb'],dtype=np.uint8))
            K=np.asarray(v['intrinsic_K'],float);E=np.asarray(v['extrinsic_cv'],float)
            if K.shape!=(3,3) or E.shape!=(3,4) or not np.isfinite(K).all() or not np.isfinite(E).all():raise ValueError('invalid camera calibration')
            self.views[name]={'rgb':im.convert('RGB').copy(),'intrinsic_K':K,'extrinsic_cv':E}
        if 'head' not in self.views:raise ValueError('head required')
    def _new(self, typ, value):
        self.counter+=1;key=f'{typ}_{self.counter}';self.outputs[key]=(typ,value);return key
    def _get(self, key, typ):
        if key not in self.outputs or self.outputs[key][0]!=typ:raise ValueError('unknown or wrong-type tool id')
        return self.outputs[key][1]
    def _view(self,name):
        if name not in self.views:raise ValueError('unknown view')
        return self.views[name]
    def _perception(self, path, body):
        if self.phase_cache is None:return _post(self.perception_url,path,body),False
        return self.phase_cache.call(self.perception_url,path,body,_post)
    def run(self, action):
        start=time.monotonic(); name=action.get('tool'); args=action.get('args',{});image=None
        if not isinstance(args,dict):raise ValueError('tool args must be object')
        if name=='qwen_ground':
            v=self._view(args['view']);response=_post(self.ground_url,'/ground',{'image':_image_data(v['rgb'],(320,240)),'instruction':str(args['text'])[:500]})
            if response.get('coordinate_system')!='normalized_1000':raise ValueError('unknown grounding coordinates')
            points=parse_grounding(response['text'],*v['rgb'].size,normalized=True)
            result={'candidates':points,'view':args['view'],'model':response.get('model')}
        elif name=='sam_mask':
            v=self._view(args['view']);point=args['point_xy'];r,cache_hit=self._perception('/segment',{'image_base64':_image_data(v['rgb']),'point_xy':point})
            with np.load(io.BytesIO(base64.b64decode(r['npz_base64'])),allow_pickle=False) as z:mask=np.asarray(z['mask'],bool);score=float(z['score'])
            ys,xs=np.nonzero(mask)
            if len(xs)==0:raise ValueError('empty SAM mask')
            mid=self._new('mask',{'view':args['view'],'array':mask});result={'mask_id':mid,'score':score,'centroid_xy':[float(xs.mean()),float(ys.mean())],'bbox_xyxy':[int(xs.min()),int(ys.min()),int(xs.max()),int(ys.max())],'cache_hit':cache_hit}
        elif name=='depth':
            model=args.get('model','DA');v=self._view(args['view'])
            if model=='DA':
                r,cache_hit=self._perception('/depth',{'image_base64':_image_data(v['rgb']),'metric':True})
                with np.load(io.BytesIO(base64.b64decode(r['npz_base64'])),allow_pickle=False) as z:d=np.asarray(z['depth'],float)
                label='DA metric'
            elif model=='VGGT':
                import cv2
                other=self._view(args['other_view'])
                if args['other_view']==args['view']:raise ValueError('VGGT needs distinct views')
                r,cache_hit=self._perception('/multiview_3d',{'images_base64':[_image_data(v['rgb']),_image_data(other['rgb'])],'calibrated_extrinsics_cv':[v['extrinsic_cv'].tolist(),other['extrinsic_cv'].tolist()]})
                with np.load(io.BytesIO(base64.b64decode(r['npz_base64'])),allow_pickle=False) as z:
                    raw=np.asarray(z['metric_depth'][0,0]).squeeze();coords=np.asarray(z['original_coords'][0]);x1,y1,x2,y2=map(lambda x:int(round(float(x))),coords[:4]);crop=raw[y1:y2,x1:x2]
                    if crop.size==0:raise ValueError('empty VGGT crop')
                    d=cv2.resize(crop,v['rgb'].size,interpolation=cv2.INTER_LINEAR).astype(float)
                label='VGGT calibrated-baseline metric (not validated at target)'
            else:raise ValueError('unsupported depth model; choose DA or VGGT')
            if d.shape!=(v['rgb'].height,v['rgb'].width):raise ValueError('depth size mismatch')
            did=self._new('depth',{'view':args['view'],'array':d});result={'depth_id':did,'model':label,'units':'m','cache_hit':cache_hit}
        elif name=='stereo_correct_depth':
            d=self._get(args['depth_id'],'depth');v=self._view(d['view']);other=self._view(args['other_view'])
            if args['other_view']==d['view']:raise ValueError('distinct views required')
            xy,z=stereo_matches(np.asarray(v['rgb']),np.asarray(other['rgb']),v['intrinsic_K'],other['intrinsic_K'],v['extrinsic_cv'],other['extrinsic_cv'],ratio=.85,max_epipolar_px=1.5,mutual=True,min_angle_deg=1.)
            fit=correction(d['array'],xy,z,minimum=3)
            if fit is None:raise ValueError('insufficient robust stereo scale support; do not trust uncorrected metric depth')
            corrected=d['array']*fit['factor'];did=self._new('depth',{'view':d['view'],'array':corrected,'stereo_fit':fit})
            result={'depth_id':did,'source_depth_id':args['depth_id'],'other_view':args['other_view'],'fit':fit,'caveat':'global stereo/model scale; not necessarily accurate at target'}
        elif name=='backproject':
            d=self._get(args['depth_id'],'depth');v=self._view(d['view']);xy=args['point_xy'];x,y=map(lambda x:int(round(float(x))),xy)
            if not (0<=x<v['rgb'].width and 0<=y<v['rgb'].height):raise ValueError('outside image')
            depth=d['array'][y,x];world=backproject(xy,depth,v['intrinsic_K'],v['extrinsic_cv']);point=(self.base@np.r_[world,1])[:3];pid=self._new('point',point.tolist())
            result={'point_id':pid,'point_base_m':point.tolist(),'view':d['view'],'depth_m':float(depth),'depth_source':'stereo_corrected' if 'stereo_fit' in d else 'uncorrected_model','stereo_fit':d.get('stereo_fit')}
        elif name=='stereo_triangulate':
            av=[]
            for i in (1,2):
                view=self._view(args['view'+str(i)]);av.append({'intrinsic_K':view['intrinsic_K'],'extrinsic_cv':view['extrinsic_cv'],'point_xy':args['point'+str(i)+'_xy']})
            if args['view1']==args['view2']:raise ValueError('distinct views required')
            r=triangulate(*av);point=(self.base@np.r_[r.pop('point_world_m'),1])[:3];pid=self._new('point',point.tolist());result={'point_id':pid,'point_base_m':point.tolist(),**r}
        elif name=='crop_zoom':
            v=self._view(args['view']);box=tuple(map(int,args['box_xyxy']));w,h=v['rgb'].size
            if not (0<=box[0]<box[2]<=w and 0<=box[1]<box[3]<=h):raise ValueError('invalid crop')
            scale=int(args.get('scale',4))
            if not 1<=scale<=6:raise ValueError('invalid zoom')
            image=v['rgb'].crop(box).resize(((box[2]-box[0])*scale,(box[3]-box[1])*scale));result={'box_xyxy':box,'scale':scale,'pixel_coordinates':'crop pixels map to original by divide scale then add box origin'}
        elif name=='project':
            v=self._view(args['view']);p=np.asarray(self._get(args['point_id'],'point'));ref=np.linalg.inv(self.base)@np.r_[p,1];cam=v['extrinsic_cv']@ref
            if cam[2]<=0:raise ValueError('point behind camera')
            q=v['intrinsic_K']@cam;xy=(q[:2]/q[2]).tolist();image=v['rgb'].copy();draw=ImageDraw.Draw(image);x,y=xy;draw.ellipse((x-5,y-5,x+5,y+5),outline='red',width=3);result={'point_xy':xy,'view':args['view'],'in_frame':bool(0<=x<v['rgb'].width and 0<=y<v['rgb'].height)}
        elif name=='memory_get':result={'objects':self.memory}
        elif name=='memory_set':
            oid=str(args['object_id']);matches=[x for x in self.memory if str(x.get('id'))==oid]
            if len(matches)!=1:raise ValueError('unknown object')
            p=self._get(args['point_id'],'point');matches[0]['point_base_m']=p;result={'object_id':oid,'point_base_m':p,'note':'proposed local update; host must commit after validation'}
        else:raise ValueError('unknown tool')
        return _json({'tool':name,'result':result,'latency_s':round(time.monotonic()-start,4)}),image
