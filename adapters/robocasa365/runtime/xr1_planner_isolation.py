"""Run planner subprocess launches in a worker started before simulator EGL setup.

This is an experimental infrastructure isolation, not a camera validity fix.
Only prompts and policy-visible images cross the local pipe; no simulator or
scorer handle is passed to the worker.
"""
import multiprocessing as mp
from pathlib import Path


def _worker(pipe,effort):
    import planner
    from xr1_planner_host import configure
    configure(planner)
    instance=None
    pipe.send(('ready',None))
    while True:
        try: msg=pipe.recv()
        except EOFError: break
        op=msg[0]
        if op=='close':break
        try:
            if op=='init':
                if instance is not None:raise RuntimeError('planner already initialized')
                instance=planner.Planner(Path(msg[1]),effort=effort,max_calls=128,token_cap=100_000_000)
                result=None
            elif op=='call' and instance is not None:
                result=instance.call(*msg[1:])
            elif op=='budget_snapshot' and instance is not None:
                result=instance.budget_snapshot()
            else:raise RuntimeError('invalid planner worker operation')
            pipe.send(('ok',result,instance.attempt_count))
        except BaseException as exc:
            pipe.send(('error',type(exc).__name__,str(exc),instance.attempt_count if instance is not None else 0))
    pipe.close()


class IsolatedPlanner:
    def __init__(self,effort='high'):
        if effort not in ('low','high'):raise ValueError('invalid planner effort')
        self.effort=effort
        ctx=mp.get_context('spawn');self._pipe,remote=ctx.Pipe();self._process=ctx.Process(target=_worker,args=(remote,effort),daemon=True);self._process.start();remote.close()
        if not self._pipe.poll(60):self.close();raise RuntimeError('planner worker startup timeout')
        if self._pipe.recv()!=('ready',None):self.close();raise RuntimeError('planner worker startup failed')
        self.attempt_count=0;self.max_calls=128;self.initialized=False
    def _request(self,msg):
        import planner
        try:
            self._pipe.send(msg)
            if not self._pipe.poll(600):raise RuntimeError('planner worker response timeout')
            response=self._pipe.recv()
        except (BrokenPipeError,EOFError,OSError) as exc:raise planner.PlannerInfrastructureFailure('planner worker unavailable') from exc
        if response[0]=='ok':self.attempt_count=response[2];return response[1]
        self.attempt_count=response[3];kind,message=response[1:3]
        exceptions={'PlannerInfrastructureFailure':planner.PlannerInfrastructureFailure,'BudgetExhausted':planner.BudgetExhausted,'TokenBudgetExhausted':planner.TokenBudgetExhausted,'RunBudgetExhausted':planner.RunBudgetExhausted,'ValueError':ValueError,'TypeError':TypeError,'KeyError':KeyError,'IndexError':IndexError}
        raise exceptions.get(kind,planner.PlannerInfrastructureFailure)(message)
    def initialize(self,directory):
        if self.initialized:raise RuntimeError('planner already initialized')
        self._request(('init',str(directory)));self.initialized=True
    def call(self,prompt,images,expected):
        if not self.initialized:raise RuntimeError('planner not initialized')
        return self._request(('call',prompt,images,expected))
    def budget_snapshot(self):
        if not self.initialized:raise RuntimeError('planner not initialized')
        return self._request(('budget_snapshot',))
    def close(self):
        if getattr(self,'_process',None) is None:return
        try:self._pipe.send(('close',))
        except (BrokenPipeError,EOFError,OSError):pass
        self._process.join(timeout=5)
        if self._process.is_alive():self._process.terminate();self._process.join(timeout=5)
        self._pipe.close();self._process=None
