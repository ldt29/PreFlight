"""Same frozen SAM method, pinned weights, device-only optimization, phase timers."""
import json,os,time
from pathlib import Path
from xr1_target_marks import SamProposals as OriginalSamProposals

class TimedSamProposals(OriginalSamProposals):
    def __init__(self,model='facebook/sam-vit-base',device='cpu'):
        import torch
        self.profile_device=device
        pinned=os.environ.get('PREFLIGHT_SAM_MODEL', model)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision('highest')
        self.torch=torch;start=time.perf_counter()
        super().__init__(model=str(pinned),device=device)
        self._sync();self.write({'phase':'load','elapsed_s':time.perf_counter()-start,'pid':os.getpid(),'device':device,'dtype':str(self.generator.model.dtype),'pinned_model':str(pinned)})

    def _sync(self):
        if self.profile_device.startswith('cuda'):self.torch.cuda.synchronize(self.profile_device)

    def write(self,row):
        trace=os.environ.get('LATENCY_SAM_TRACE')
        if trace:
            with Path(trace).open('a') as f:f.write(json.dumps(row,allow_nan=False)+'\n')

    def __call__(self,rgb):
        from xr1_general_sensors import array_sha
        self._sync();start=time.perf_counter();out=super().__call__(rgb);self._sync()
        self.write({'phase':'proposals','device':self.profile_device,'elapsed_s':time.perf_counter()-start,'rgb_sha':array_sha(rgb),'mask_count':len(out),'time_ns':time.time_ns(),'cache_hit':False})
        return out
