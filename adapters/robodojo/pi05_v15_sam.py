"""Public RGB-only SAM2 automatic proposals; no text/target/private prompts.

Uses installed SAM2 Apache2 repo2b90b9f and the existing local SAM2.1 large
checkpoint. Model inference is learned perception; postprocessing is frozen.
"""
import argparse,base64,io,json,os,sys,time
from pathlib import Path
import numpy as np
from PIL import Image

SAM_ROOT=Path(os.environ.get('SAM2_ROOT', './third_party/sam2'))
CHECKPOINT=Path(os.environ.get('SAM2_CHECKPOINT', str(SAM_ROOT/'checkpoints/sam2.1_hiera_large.pt')))
CONFIG={'points_per_side':32,'points_per_batch':64,'pred_iou_thresh':.8,'stability_score_thresh':.95,
    'crop_n_layers':1,'crop_n_points_downscale_factor':2,'min_mask_region_area':0,'output_mode':'binary_mask'}


class Segmenter:
    def __init__(self):
        sys.path.insert(0,str(SAM_ROOT))
        import torch
        from sam2.build_sam import build_sam2
        from sam2.automatic_mask_generator import SAM2AutomaticMaskGenerator
        self.torch=torch
        model=build_sam2('configs/sam2.1/sam2.1_hiera_l.yaml',str(CHECKPOINT),device='cuda',apply_postprocessing=False)
        self.generator=SAM2AutomaticMaskGenerator(model,**CONFIG)
    def __call__(self,rgb):
        rgb=np.asarray(rgb)
        if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[-1]!=3:raise ValueError('native RGB required')
        self.torch.cuda.synchronize();start=time.perf_counter()
        with self.torch.inference_mode(),self.torch.autocast('cuda',dtype=self.torch.bfloat16):
            result=self.generator.generate(rgb)
        self.torch.cuda.synchronize()
        rows=[{'mask':np.asarray(r['segmentation'],bool),'score':float(r['predicted_iou']),
            'stability_score':float(r['stability_score']),'bbox':r['bbox']} for r in result]
        return rows,{'latency_s':time.perf_counter()-start,'model':'SAM2.1_hiera_large','config':CONFIG,'proposal_count':len(rows),'input_rgb_sha256':__import__('hashlib').sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest()}


def encode(rows):
    data=io.BytesIO();masks=np.stack([r['mask'] for r in rows]) if rows else np.zeros((0,0,0),bool)
    np.savez_compressed(data,masks=masks,scores=np.array([r['score'] for r in rows]),stability=np.array([r['stability_score'] for r in rows]))
    return data.getvalue()


def decode(data):
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        return [{'mask':m.copy(),'score':float(s),'stability_score':float(t)} for m,s,t in zip(z['masks'],z['scores'],z['stability'])]


def serve(port):
    from http.server import BaseHTTPRequestHandler,HTTPServer
    model=Segmenter()
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path!='/propose':self.send_error(404);return
            try:
                n=int(self.headers['Content-Length'])
                if not 0<n<5_000_000:raise ValueError('RGB payload size')
                request=json.loads(self.rfile.read(n))
                if set(request)!={'image_base64'}:raise ValueError('RGB-only request, no target prompt')
                rgb=np.asarray(Image.open(io.BytesIO(base64.b64decode(request['image_base64'],validate=True))).convert('RGB'))
                rows,metadata=model(rgb);body=json.dumps({'npz_base64':base64.b64encode(encode(rows)).decode(),'metadata':metadata}).encode()
                self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
            except Exception as exc:self.send_error(500,explain=type(exc).__name__+': '+str(exc)[:180])
    print('DOJO_V15_SAM_READY',flush=True);HTTPServer(('127.0.0.1',port),Handler).serve_forever()


def request(rgb,url,timeout):
    from urllib.request import Request,build_opener,ProxyHandler
    from urllib.parse import urlparse
    u=urlparse(url)
    if u.scheme!='http' or u.hostname not in ('127.0.0.1','localhost') or not u.port:raise ValueError('loopback SAM service required')
    image=io.BytesIO();Image.fromarray(np.asarray(rgb)).save(image,format='PNG')
    body=json.dumps({'image_base64':base64.b64encode(image.getvalue()).decode()}).encode()
    req=Request(url.rstrip('/')+'/propose',data=body,headers={'Content-Type':'application/json'},method='POST')
    with build_opener(ProxyHandler({})).open(req,timeout=timeout) as response:result=json.load(response)
    return decode(base64.b64decode(result['npz_base64'],validate=True)),result['metadata']

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,required=True);a=p.parse_args();serve(a.port)
