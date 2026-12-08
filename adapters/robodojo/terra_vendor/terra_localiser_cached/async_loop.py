"""Episode-level nonblocking re-anchoring; fast tracking stays in executor."""
from concurrent.futures import ThreadPoolExecutor
import copy

class AsyncLocaliser:
    EVENTS={'phase_start','stall','low_confidence','conflict','after_grasp'}
    def __init__(self,localiser,budget=10):
        if not 1<=budget<=10:raise ValueError('episode budget out of range')
        self.localiser=localiser;self.budget=budget;self.calls=0;self.pool=ThreadPoolExecutor(max_workers=1);self.future=None;self.anchor=None
    def submit(self,event,**observation):
        if event not in self.EVENTS:raise ValueError('unrecognized event')
        if self.future is not None or self.calls>=self.budget:return False
        # Caller must not mutate source arrays while the copy is made.
        snapshot=copy.deepcopy(observation);self.calls+=1
        self.future=self.pool.submit(self.localiser.localise,**snapshot);return True
    def poll(self):
        if self.future is None or not self.future.done():return None
        try:result=self.future.result()
        except Exception as exc:result={'status':'error','pause_reason':'infra error','error':str(exc)}
        self.future=None
        # Executor decides whether an observation-time result is still valid.
        return result
    def close(self):self.pool.shutdown(wait=False,cancel_futures=True)
