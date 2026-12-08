"""Native-seed XR1 MiBoT wrapper for one dedicated serialized policy process.

The installed RoboCasa checkpoint draws action noise from the torch RNG and
does not accept a seed argument. fork_rng restores CPU and visible GPU RNG
states even on exceptions. Full-model parity is checked separately.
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
                torch.manual_seed(seed)
                if devices:torch.cuda.manual_seed_all(seed)
                with torch.inference_mode():return self.model(**inputs)
