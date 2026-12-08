"""Bounded, inspectable model-selected tools before final semantic WHICH.

No fallback to a static selector on malformed/budget/timeout decisions. All model
invocations are through the supplied (optionally episode-paced) callable. Outputs
over registered token ceilings remain in cost records and cannot authorize G1.
"""
import copy
import io
import json
import time

from PIL import Image, ImageDraw

from pi05_v15_tools import SCHEMA, validate_message

PROMPT = '''You are the semantic WHICH agent for a robot. Choose the task phase
and current numbered object/part mark; the host alone produces geometry, actuator,
strength, schedule, checks and actions. Never output coordinates, directions,
offsets, boxes, action indices, code or metric targets. You may inspect public
perception/geometry by returning one tool_call JSON envelope from the supplied
tool_use_v1 schema. The host returns a typed result and any images. Inspect those
results and choose your next tool or final_choice. You choose names/order/query;
there is no mandatory fixed sequence. Do not use CLI/files/network/native tools.

All raw/all-view RGB-D and current marks remain visible, including both wrists.
SAM masks are class-agnostic hypotheses, not verified task objects or parts. An
upper-support mask suggests a visible horizontal surface, not a generic handle,
grasp contact or success point. Select a task-valid source functional part during
approach. If current host_native_endpoint_proximity_order is visible, prefer the
task-valid object closest in that ordering to the current native C0 endpoint,
then its supported functional part. Ignore robot/table masks semantically. This
order is geometry context, not proof of identity or adequacy. Without it do not
infer an unseen candidate. Never judge fine geometric directions yourself.

Object choice and functional-part choice are separate. Proximity ordering helps
identify WHICH object the native proposal approaches; it does not choose the
best part mark on that object. After identifying the object, inspect/select its
visible required functional-part support, even if that mark occurs later than
its whole-object silhouette in the ordering. A successful body-centroid measure
only establishes public depth support; it does not validate the required part.
Do not commit a whole-object body mark in place of an available, visually matching
functional-part mark. If the required part cannot be supported, report the
observable missing-part reason instead of treating body depth as part evidence.

Request supported inspections when useful (for example crop_zoom, measure,
segment current cached masks, local_points on a current whole-object parent, project, track); failed/unsupported evidence is not
confirmation. Each tool uses opaque current refs from the catalogue. An approach
final choice MUST cite a successful current perception/geometry receipt covering
its selected mark. Crop or memory alone is insufficient. measure/track/check
previews cannot commit geometry/trust. The host checks the final current target
again. Missing current evidence means native handoff, never use a stale target.
The model cannot override approach/grasp/identity/stand-off/native checks.
The catalogue reports remaining inspection slots after reserving the planner and
verifier. With one slot, prefer a single useful current measurement or
local_points call; the latter reports which new marks have current depth preview.
Only visually matching, individually measured marks may cite that receipt.

At most4modelmessages including final,6tools/review. Return <=512tokens/message.
Use final_choice by the last allowed message or when inspection time ends. Be
concise: observable evidence/recheck, no hidden reasoning transcript. Veto only
target_not_visible/identity_contradiction/no_supported_mark with visible reason.
Nonapproach phase labels hand control to native; they do not authorize place or
contact actions. Final_WHICH never means task success. Return ONLY a single JSON
object following the provided schema. No markdown or prose outside JSON.
'''

# Observation guidance deliberately withholds the unexecuted policy candidate.
# Keep this contract separate so other registered modes retain their prompts.
OBSERVATION_PROMPT = PROMPT.replace(
    '''If current host_native_endpoint_proximity_order is visible, prefer the
task-valid object closest in that ordering to the current native C0 endpoint,
then its supported functional part. Ignore robot/table masks semantically. This
order is geometry context, not proof of identity or adequacy. Without it do not
infer an unseen candidate. Never judge fine geometric directions yourself.''',
    '''Use current public images and gripper state to identify the observable
phase and a task-valid visible object and functional part. The unexecuted native
candidate and its endpoint are unavailable and candidate alignment is not your
job in this mode. Their absence alone is not a reason to forgo identification.
Do not infer an unseen candidate. If the phase or target is genuinely ambiguous,
report unknown or veto with the observable reason; do not assume approach.
Ignore robot/table masks semantically. Never judge fine geometric directions.'''
).replace(
    '''Proximity ordering helps
identify WHICH object the native proposal approaches; it does not choose the
best part mark on that object.''',
    '''Public visual evidence must support both the object and its functional part.'''
)


def prompt_for_mode(mode):
    return OBSERVATION_PROMPT if mode == 'observation_guidance' else PROMPT


def append_images(base_png, images):
    if not images:
        return base_png
    base = Image.open(io.BytesIO(base_png)).convert('RGB')
    tiles = [Image.open(io.BytesIO(data)).convert('RGB') for data in images]
    out = Image.new('RGB', (max(base.width, sum(t.width for t in tiles)), base.height+544), 'black')
    out.paste(base, (0, 0))
    draw = ImageDraw.Draw(out)
    x = 0
    for i, tile in enumerate(tiles):
        draw.text((x+2, base.height+2), 'Latest tool image '+str(i), fill='white')
        out.paste(tile, (x, base.height+24))
        x += tile.width
    data = io.BytesIO()
    out.save(data, format='PNG')
    return data.getvalue()


def run_tools(request, png, tools, ask, *, emit=None, clock=time.monotonic):
    """Return typed host disposition plus every attempted model/tool receipt.

    The caller sets the frozen PROMPT and writes raw model/artifact records. This
    function does not alter backend globals, native RNG, policy or committed state.
    """
    trace = []
    tokens = {'input_tokens': 0, 'output_tokens': 0, 'cached_input_tokens': 0}
    last_images = []
    schema_failures = 0
    attempted_calls = 0
    def finish(status, reason, decision=None):
        tools.closed = True
        return {'status': status, 'reason': reason, 'decision': decision,
                'model_calls': attempted_calls, 'schema_failures': schema_failures,
                'tokens': tokens, 'trace': trace, 'tool_calls': copy.deepcopy(tools.calls),
                'hypotheses': copy.deepcopy(tools.notes), 'elapsed_s': clock()-tools.started,
                'failure_scope': None if status == 'ok' else 'host_resource_or_API',
                'provider_HTTP_counts': 'unknown unless the supplied backend instruments them'}
    for index in range(4):
        remaining = 90-(clock()-tools.started)
        if remaining <= 0:
            return finish('resource_unavailable', 'review_wall_deadline')
        if tokens['input_tokens'] >= 120000 or tokens['output_tokens'] >= 2048:
            return finish('resource_unavailable', 'review_token_budget')
        slot_fn=getattr(tools,'inspection_slots',None)
        slots=slot_fn() if slot_fn is not None else 6-len(tools.calls)
        catalogue=tools.catalogue();catalogue['inspection_slots_remaining']=slots
        message = {'api_version': 'tool_use_v1', 'base_context': copy.deepcopy(request),
            'tool_catalogue': catalogue, 'model_message_schema': SCHEMA,
            'conversation': copy.deepcopy(trace), 'messages_remaining_including_this': 4-index,
            'inspection_allowed': index < 3 and remaining > 20 and len(tools.calls) < 6 and slots>0,
            'final_required': index == 3 or remaining <= 20 or len(tools.calls) >= 6 or slots<=0,
            'review_remaining_wall_s': remaining,
            'response_output_tokens_ceiling': 512}
        # Existing CLI wrappers expose timeout; preserve their original values.
        chain = ask
        changed = []
        while chain is not None:
            if hasattr(chain, 'timeout'):
                changed.append((chain, chain.timeout))
                chain.timeout = min(chain.timeout, 25., remaining)
            chain = getattr(chain, 'inner', None)
        attempted_calls += 1
        start = clock()
        try:
            reply = ask(message, append_images(png, last_images), 'low')
        except Exception as exc:
            reply = {'status': 'error', 'output': None, 'error': type(exc).__name__+': '+str(exc)[:200], 'tokens': None}
        finally:
            for obj, timeout in changed:
                obj.timeout = timeout
        record = {'kind': 'model_message', 'index': index,
                  'request': message, 'reply': copy.deepcopy(reply), 'elapsed_s': clock()-start}
        # Do not recursively include earlier request copies in future contexts.
        transcript = {'kind': 'model_message', 'index': index, 'reply': copy.deepcopy(reply)}
        trace.append(transcript)
        if emit:
            emit(record)
        usage = reply.get('tokens')
        if isinstance(usage, dict) and all(type(usage.get(k)) is int and usage[k] >= 0 for k in ('input_tokens', 'output_tokens')):
            for key in tokens:
                tokens[key] += int(usage.get(key, 0))
        else:
            return finish('resource_unavailable', 'unknown_model_usage')
        if reply.get('status') != 'ok':
            return finish('backend_error', 'model_call_'+str(reply.get('status')))
        if usage['output_tokens'] > 512 or tokens['output_tokens'] > 2048 or tokens['input_tokens'] > 120000:
            return finish('resource_unavailable', 'observed_model_token_ceiling_exceeded')
        if clock()-tools.started > 90 or clock()-start > 25:
            return finish('resource_unavailable', 'late_model_result')
        try:
            output = validate_message(reply.get('output'))
            if output['kind'] == 'final_choice':
                return finish('ok', 'semantic_commit', tools.final(output))
            if message['final_required']:
                return finish('resource_unavailable', 'tool_request_after_final_reserve')
            result, last_images = tools.dispatch(output)
        except ValueError as exc:
            schema_failures += 1
            return finish('invalid_API', str(exc))
        tool_message = {'kind': 'tool_result', 'result': result}
        trace.append(tool_message)
        if emit:
            emit(tool_message)
    return finish('resource_unavailable', 'model_message_budget')
