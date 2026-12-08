"""Local RGB-only perception service. Never accesses simulator state."""
import argparse, base64, io, json, os, sys, time, threading, types, importlib
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(os.environ.get('TOOLS3D_ROOT', './models_3d'))
CKPT = ROOT / 'checkpoints' / 'attempt_001'
sys.path.insert(0, str(ROOT / 'depth_anything_v2'))
sys.path.insert(0, str(ROOT / 'sam2'))
sys.path.insert(0, str(ROOT / 'vggt'))

def baseline_scale(predicted_extrinsics, calibrated_extrinsics):
    """Scale from known camera baseline; both arrays are OpenCV world-to-camera [N,3,4]."""
    p=np.asarray(predicted_extrinsics,dtype=np.float64)
    c=np.asarray(calibrated_extrinsics,dtype=np.float64)
    if p.ndim!=3 or p.shape[1:]!=(3,4) or c.shape!=p.shape or len(p)<2:
        raise ValueError('extrinsics must have matching [N,3,4] shape with N>=2')
    if not np.isfinite(p).all() or not np.isfinite(c).all():raise ValueError('extrinsics must be finite')
    def centers(E):return -np.einsum('nij,nj->ni',np.transpose(E[:,:,:3],(0,2,1)),E[:,:,3])
    pc,cc=centers(p),centers(c); ratios=[]
    for i in range(len(p)):
        for j in range(i+1,len(p)):
            pred=float(np.linalg.norm(pc[i]-pc[j])); known=float(np.linalg.norm(cc[i]-cc[j]))
            if pred>1e-6 and known>1e-4:ratios.append(known/pred)
    if not ratios:raise ValueError('degenerate predicted or calibrated camera baseline')
    return float(np.median(ratios))

class Models:
    def __init__(self):
        import torch
        self.torch = torch
        if not torch.cuda.is_available(): raise RuntimeError('CUDA is required')
        self.cache = {}; self.lock = threading.RLock()
    def depth_model(self, metric):
        key = 'metric' if metric else 'relative'
        if key not in self.cache:
            if metric:
                # The upstream metric and relative trees share the same package name.
                package = types.ModuleType('_tools3d_metric_depth')
                package.__path__ = [str(ROOT / 'depth_anything_v2/metric_depth/depth_anything_v2')]
                sys.modules[package.__name__] = package
                cls = importlib.import_module('_tools3d_metric_depth.dpt').DepthAnythingV2
                path = CKPT/'depth_metric_vits.pth'; extra = {'max_depth':20}
            else:
                from depth_anything_v2.dpt import DepthAnythingV2 as cls
                path = ROOT/'checkpoints/depth_v2_small/depth_anything_v2_vits.pth'; extra = {}
            model = cls(encoder='vits', features=64, out_channels=[48,96,192,384], **extra)
            model.load_state_dict(self.torch.load(path, map_location='cpu', weights_only=True))
            self.cache[key] = model.to('cuda').eval()
        return self.cache[key]
    def sam(self):
        if 'sam' not in self.cache:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
            model = build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml',str(CKPT/'sam2.1_hiera_large.pt'),device='cuda',apply_postprocessing=False)
            self.cache['sam'] = SAM2ImagePredictor(model)
        return self.cache['sam']
    def vggt(self):
        if 'vggt' not in self.cache:
            from vggt.models.vggt import VGGT
            from safetensors.torch import load_file
            model=VGGT(); model.load_state_dict(load_file(str(CKPT/'vggt_model.safetensors'),device='cpu'))
            self.cache['vggt']=model.to('cuda').eval()
        return self.cache['vggt']
    def timed(self, fn):
        with self.lock, self.torch.inference_mode():
            self.torch.cuda.synchronize(); start=time.perf_counter()
            result=fn()
            self.torch.cuda.synchronize(); return result,time.perf_counter()-start
    def depth(self, image, metric):
        import cv2
        with self.lock:
            model=self.depth_model(metric)
            return self.timed(lambda:model.infer_image(cv2.cvtColor(np.asarray(image.convert('RGB')),cv2.COLOR_RGB2BGR)).astype(np.float32))
    def segment(self, image, point):
        x,y=point; w,h=image.size
        if not 0<=x<w or not 0<=y<h: raise ValueError('point outside image')
        def run():
            predictor=self.sam()
            predictor.set_image(np.asarray(image.convert('RGB')))
            masks,scores,_=predictor.predict(point_coords=np.array([[x,y]],np.float32),point_labels=np.array([1]),multimask_output=True)
            i=int(np.argmax(scores));return {'mask':masks[i].astype(np.uint8),'score':np.asarray(scores[i],np.float32)}
        return self.timed(run)
    def multiview(self, images, calibrated_extrinsics=None):
        if len(images)<2: raise ValueError('at least two RGB images required')
        from vggt.utils.load_fn import load_and_preprocess_images_square
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri
        inputs=[]
        for image in images:
            b=io.BytesIO(); image.convert('RGB').save(b,format='PNG'); b.seek(0); inputs.append(b)
        def run():
            model=self.vggt()
            data,coordinates=load_and_preprocess_images_square(inputs,target_size=518)
            data=data.to('cuda')
            with self.torch.autocast('cuda',dtype=self.torch.bfloat16): pred=model(data)
            extr,intr=pose_encoding_to_extri_intri(pred['pose_enc'],data.shape[-2:])
            result={k:pred[k].float().cpu().numpy() for k in ('depth','depth_conf','world_points','world_points_conf') if k in pred}
            result.update(extrinsic=extr.float().cpu().numpy(),intrinsic=intr.float().cpu().numpy(),original_coords=coordinates.numpy())
            if calibrated_extrinsics is not None:
                scale=baseline_scale(result['extrinsic'][0],calibrated_extrinsics)
                result['baseline_scale']=np.asarray(scale,dtype=np.float32)
                result['metric_depth']=result['depth']*scale
                result['scaled_world_points']=result['world_points']*scale
            return result
        return self.timed(run)

def encode_npz(**arrays):
    buf=io.BytesIO(); np.savez_compressed(buf,**arrays); return base64.b64encode(buf.getvalue()).decode('ascii')
def decode_image(data): return Image.open(io.BytesIO(base64.b64decode(data,validate=True))).convert('RGB')

def main():
    p=argparse.ArgumentParser(); sub=p.add_subparsers(dest='cmd',required=True)
    d=sub.add_parser('depth');d.add_argument('image');d.add_argument('output');d.add_argument('--repeat',type=int,default=1);d.add_argument('--metric',action='store_true')
    s=sub.add_parser('serve');s.add_argument('--host',default='127.0.0.1');s.add_argument('--port',type=int,default=8135)
    args=p.parse_args(); models=Models()
    if args.cmd=='depth':
        image=Image.open(args.image); times=[]
        for _ in range(args.repeat): result,t=models.depth(image,args.metric);times.append(t)
        with open(args.output,'xb') as f:np.savez_compressed(f,depth=result)
        print(json.dumps({'shape':list(result.shape),'kind':'metric_depth' if args.metric else 'relative_depth','units':'meters' if args.metric else 'arbitrary','latency_s':times,'path':args.output}));return
    from fastapi import FastAPI, HTTPException
    import uvicorn
    from pydantic import BaseModel
    class DepthRequest(BaseModel):
        image_base64:str
        metric:bool=True
    class SegmentRequest(BaseModel):
        image_base64:str
        point_xy:list[float]
    class MultiRequest(BaseModel):
        images_base64:list[str]
        calibrated_extrinsics_cv:list[list[list[float]]]|None=None
    app=FastAPI()
    @app.get('/health')
    def health(): return {'depth':'available','segment':'point_prompt_sam2','multiview_3d':'vggt','object_3d':'unavailable','loaded':list(models.cache)}
    @app.post('/depth')
    def get_depth(req:DepthRequest):
        result,t=models.depth(decode_image(req.image_base64),req.metric)
        return {'npz_base64':encode_npz(depth=result),'kind':'metric_depth' if req.metric else 'relative_depth','units':'meters' if req.metric else 'arbitrary','latency_s':t,'shape':list(result.shape)}
    @app.post('/segment')
    def segment(req:SegmentRequest):
        if len(req.point_xy)!=2:raise HTTPException(400,'point_xy must contain x,y')
        result,t=models.segment(decode_image(req.image_base64),req.point_xy)
        return {'npz_base64':encode_npz(**result),'latency_s':t,'prompt':'point_xy','model':'SAM2.1'}
    @app.post('/multiview_3d')
    def multiview(req:MultiRequest):
        if len(req.images_base64)<2:raise HTTPException(400,'at least two images required')
        try:result,t=models.multiview([decode_image(x) for x in req.images_base64],req.calibrated_extrinsics_cv)
        except ValueError as e:raise HTTPException(400,str(e)) from e
        return {'npz_base64':encode_npz(**result),'latency_s':t,'scale':'calibrated_baseline' if req.calibrated_extrinsics_cv is not None else 'unanchored','cameras':'predicted; calibration used only for baseline magnitude'}
    @app.post('/object_3d')
    def unavailable():raise HTTPException(503,'SAM3D backend and checkpoint are not installed')
    uvicorn.run(app,host=args.host,port=args.port)
if __name__=='__main__':main()
