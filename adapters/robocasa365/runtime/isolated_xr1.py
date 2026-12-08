"""Native-seed XR1 MiBoT wrapper for one dedicated serialized policy process.

The public Xiaomi RoboCasa MiBoT implementation uses a `seed` kwarg for the
initial action noise; it invokes torch.manual_seed internally. fork_rng restores
CPU and *all visible GPU* RNG states even on exceptions. Version and full-model
parity must be checked on the target Train checkpoint before live evaluation.
"""
from threading import Lock
import torch

class IsolatedXR1:
    def __init__(self, model):
        self.model=model
        self._lock=Lock()
    def infer(self, inputs, seed):
        if not isinstance(inputs,dict) or 'seed' in inputs:raise ValueError('inputs must be a dict without seed')
        if isinstance(seed,bool) or not isinstance(seed,int) or not 0<=seed<2**63:raise ValueError('seed must be a nonnegative 63-bit integer')
        with self._lock:
            devices=list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
            with torch.random.fork_rng(devices=devices,enabled=True):
                with torch.inference_mode():return self.model(**inputs,seed=seed)
