"""Legacy single-EGL-device hosting adapter; no policy or sampling change."""
import argparse,json,os,pathlib,runpy,sys,torch
p=argparse.ArgumentParser();p.add_argument('--script',required=True);a,rest=p.parse_known_args()
# A tiny CUDA context reserves the shared graphics card against the lead watchdog.
# It does not spin or hold policy weights on that card.
torch.cuda.set_device(0);graphics_owner=torch.empty(1,device='cuda:0')
torch.cuda.set_device(0)
print('HOST_DEVICE_MAPPING '+json.dumps({'visible':os.environ.get('CUDA_VISIBLE_DEVICES'),'policy_device':'cuda:0','renderer_device':0,'graphics_cuda_context_reserved':True}),flush=True)
if rest and rest[0]=='--':rest=rest[1:]
script=pathlib.Path(a.script).resolve();sys.path.insert(0,str(script.parent));sys.argv=[str(script)]+rest;runpy.run_path(str(script),run_name='__main__')
