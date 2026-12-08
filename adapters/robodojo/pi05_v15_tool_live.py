"""Native v1.5 semantic supplier wrapper. Qualified WHERE/HOW stay downstream."""
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from pi05_v15_marks import FIELDS, OPTIONAL


def inspection_capacity(budget):
    """Keep one paced tool each for planner and current-geometry verifier."""
    return max(0, min(64,8+8*(budget.commands//64))-budget.tools-2)


def choose(model, request, png, frames, proposal, paths, cal, state, started):
    from cf_vendor.cf_v1 import backend
    # Resolve optional validator dependencies only inside a positive semantic
    # review. Baseline/zero imports and the simulator/planner environment keep
    # their original module paths. No shared package is installed or changed.
    dependency=os.environ.get('MG_V15_TOOL_DEPENDENCIES')
    if dependency is not None:sys.path.insert(0,str(Path(dependency).resolve()))
    try:
        from pi05_v15_tools import ReviewTools
        from pi05_v15_tool_loop import prompt_for_mode, run_tools
    finally:
        if dependency is not None:sys.path.pop(0)
    memory = {}
    feedback = model.mode == 'agent'
    if feedback:
        memory = {'intervention_receipts': [copy.deepcopy(model.ledger.feedback())]}
    review_ref='native:'+hashlib.sha256(str(model.out.resolve()).encode()).hexdigest()[:24]+':'+str(model.chunk)
    def remaining_inspections():
        return inspection_capacity(model.v14_budget)
    def charge_inspection(name):
        if remaining_inspections() < 1:
            raise ValueError('planner and verifier tool credits reserved')
        return model.v14_budget.tool('agent_inspect_'+name)
    tools = ReviewTools(review_ref=review_ref,
        frames=frames, proposal=proposal, frame_ref=model._execution_frame(cal),
        filter_state=model.v15_filter if feedback else None,
        candidate_visible=model.mode != 'observation_guidance', feedback_visible=feedback,
        paths=paths, state=state, current_tcp=model._native_tcp_paths(state[None, :], cal)[0],
        memory=memory, charge=charge_inspection, inspection_slots=remaining_inspections)
    tools.started = started
    context = {'review_ref': tools.review_ref, 'frame_ref': tools.frame_ref,
        'filter_last': copy.deepcopy(tools.filter.last), 'memory': copy.deepcopy(tools.memory),
        'candidate_visible': tools.candidate_visible, 'feedback_visible': tools.feedback_visible,
        'native_state': state.tolist(), 'current_tcp_world_m': tools.current_tcp.tolist() if tools.current_tcp is not None else None,
        'scope': 'Host public snapshot for independent tool replay; not private evaluator state'}
    context_path = model.out/f'v15_tool_state_{model.chunk:04d}.json'
    context_path.open('x').write(json.dumps(context, indent=2, allow_nan=False,
        default=lambda value: value.tolist() if isinstance(value, np.ndarray) else str(value)))
    request = copy.deepcopy(request)
    request['tool_state_ref'] = {'path': str(context_path), 'sha256': hashlib.sha256(context_path.read_bytes()).hexdigest()}
    events = []
    def emit(event):
        events.append(event)
        model._log({'event': 'v15_tool_loop', 'chunk': model.chunk,
            'kind': event['kind'], 'model_index': event.get('index'),
            'result': event.get('result'), 'elapsed_s': event.get('elapsed_s')})
    old = backend.PROMPT
    try:
        backend.PROMPT = prompt_for_mode(model.mode)
        result = run_tools(request, png, tools, model.agent, emit=emit)
    finally:
        backend.PROMPT = old
    path = model.out/f'v15_tool_trace_{model.chunk:04d}.json'
    path.open('x').write(json.dumps({'result': result, 'events': events}, indent=2, allow_nan=False))
    record = {'path': str(path), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'status': result['status'], 'reason': result['reason'],
              'model_calls': result['model_calls'], 'tools': len(tools.calls),
              'hypotheses': result['hypotheses'], 'elapsed_s': result['elapsed_s']}
    decision = result['decision']
    output = {k: v for k, v in decision.items() if k in FIELDS|OPTIONAL} if decision else None
    # Unsupported semantic phases still hand off through the old host phase gate;
    # never translate them into approach or an invented actionable mark.
    if output is not None and output['phase'] in ('contact', 'done'):
        output['phase'] = 'unknown'
    return {'status': result['status'], 'output': output, 'tokens': result['tokens'],
            'latency_s': result['elapsed_s'], 'tool_use_v1': record, '_dev_proposal': tools.proposal}


def identity_guard(model, semantic_reply, started):
    """Reserve remaining review capacity for an existing mandatory identity call.

    This never changes identity logic or approves a skipped/late guard. The
    ordinary episode-paced telemetry wrapper still owns the actual invocation.
    """
    used=semantic_reply['tokens']
    messages=semantic_reply['tool_use_v1']['model_calls']
    remaining=90-(time.monotonic()-started)
    if messages>=4 or remaining<1 or used['input_tokens']>=120000 or used['output_tokens']>=2048:
        raise ValueError('mandatory identity review cannot fit registered review budget')
    def review(request,image,effort):
        before=time.monotonic();remaining=90-(before-started)
        if remaining<1:
            return {'status':'resource_unavailable','output':None,'tokens':None,'error':'identity_guard_wall_budget'}
        current=model.agent;changed=[]
        while current is not None:
            if hasattr(current,'timeout'):
                changed.append((current,current.timeout));current.timeout=min(current.timeout,25.,remaining)
            current=getattr(current,'inner',None)
        try:raw=model.agent(request,image,effort)
        finally:
            for obj,timeout in changed:obj.timeout=timeout
        result=copy.deepcopy(raw);usage=raw.get('tokens')
        valid_usage=isinstance(usage,dict) and all(type(usage.get(k)) is int and usage[k]>=0 for k in ('input_tokens','output_tokens'))
        within=valid_usage and usage['output_tokens']<=512 and used['input_tokens']+usage['input_tokens']<=120000 and used['output_tokens']+usage['output_tokens']<=2048
        if not within or time.monotonic()-before>25 or time.monotonic()-started>90:
            result=dict(raw,status='resource_unavailable',output=None,error='identity_guard_registered_review_budget')
        path=model.out/f'v15_tool_identity_guard_{model.chunk:04d}.json'
        receipt={'raw_result':raw,'accepted_result':result,'prior_semantic_messages':messages,
            'total_review_messages':messages+1,'prior_usage':used,'elapsed_s':time.monotonic()-before,
            'within_registered_review_limits':bool(within and time.monotonic()-started<=90 and time.monotonic()-before<=25)}
        path.open('x').write(json.dumps(receipt,indent=2,allow_nan=False))
        semantic_reply['tool_use_v1']['identity_guard_receipt']={'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
        return result
    return review
