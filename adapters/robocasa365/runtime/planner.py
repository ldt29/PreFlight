"""Text-only Codex adapter, with explicitly requested observation images."""
from __future__ import annotations

import json
from contextlib import contextmanager
import os
import re
import signal
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from PIL import Image

from call_budget import CallLimitReached

BASE = Path(os.environ.get('MG_XR1_MODEL_TOOLS_BASE', str(Path.home())))
CODEX = Path(os.environ.get('MG_XR1_CODEX_BINARY', 'codex'))
CODEX_ENV = Path(os.environ.get('MG_XR1_CODEX_ENV', ''))


class PointUnavailable(ValueError):
    """The image grounder returned no usable pixel."""


class PlannerInfrastructureFailure(BaseException):
    # Abort even inside a planner-written cell or task-card replay.
    pass


class RunBudgetExhausted(BaseException):
    # Global cap reached: stop the queue, do not report a normal episode.
    pass


class TokenBudgetExhausted(BaseException):
    pass


class BudgetExhausted(BaseException):
    """Cannot be swallowed by a planner-written cell's exception handler."""


class CardReplayBudgetExhausted(BudgetExhausted):
    """Stop card replay while preserving an episode call for the planner."""


class FinalDecisionBudgetExhausted(BudgetExhausted):
    """Stop a cell before it consumes the final local planner attempt."""


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result: raise ValueError(f'duplicate key {key}')
        result[key] = value
    return result


class MalformedPlannerAnswer(ValueError):
    def __init__(self, message, usage):
        super().__init__(message)
        self.usage = usage if isinstance(usage, dict) else {}


def parse_events(stdout):
    answer, usage = None, None
    pending_error = False
    completed = False
    for line in stdout.splitlines():
        event = json.loads(line)
        kind = event.get('type')
        if kind == 'item.completed':
            item = event.get('item', {})
            if item.get('type') == 'agent_message':
                answer = item.get('text')
            elif item.get('type') == 'error':
                pending_error = True
            elif item.get('type') not in ('reasoning',):
                raise RuntimeError(f'planner attempted a forbidden tool or item: {item.get("type")}')
        elif kind in ('item.started', 'item.updated'):
            item_type = event.get('item', {}).get('type')
            if item_type not in ('agent_message', 'reasoning'):
                raise RuntimeError(f'planner attempted a forbidden tool or item: {item_type}')
        elif kind == 'turn.completed':
            usage = event.get('usage')
            pending_error = False
            completed = True
        elif kind == 'error':
            pending_error = True
        elif kind in ('error', 'turn.failed'):
            raise RuntimeError(f'planner failure event: {kind}')
    if pending_error or not completed:
        raise RuntimeError('transport recovery did not complete the turn')
    if not isinstance(answer, str):
        raise ValueError('missing final agent message')
    payload = answer.strip()
    # Accept a single fenced JSON object; do not accept prose or multiple blocks.
    fenced = re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```', payload, flags=re.DOTALL | re.IGNORECASE)
    if fenced: payload = fenced.group(1)
    try:
        return json.loads(payload, object_pairs_hook=_unique), usage if isinstance(usage, dict) else {}
    except ValueError as exc:
        raise MalformedPlannerAnswer(str(exc), usage) from exc


def _capacity_rejection(stdout, stderr):
    text = (stdout + "\n" + stderr).lower()
    return any(pattern in text for pattern in ('model is at capacity', 'model at capacity', 'rate_limit_exceeded', 'server is overloaded', 'model_overloaded', 'http 429', 'status code 429'))


REQUEST_TIMEOUT_SECONDS = 120


class Planner:
    def __init__(self, directory, effort='high', max_calls=300, max_input_tokens=120000, run_budget=None, token_cap=3000000, model=None):
        if effort not in ('low','high'): raise ValueError(effort)
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.model=model or os.environ.get('MG_XR1_REVIEW_MODEL','gpt-6.1-terra')
        if not isinstance(self.model,str) or not self.model or len(self.model)>128 or any(c.isspace() for c in self.model):raise ValueError('invalid reviewer model id')
        self.effort, self.calls = effort, []
        self.max_calls, self.max_input_tokens = max_calls, max_input_tokens
        self.attempt_count, self.input_tokens = 0, 0
        self.token_cap, self.token_spent = token_cap, 0
        self.max_request_reserve = 500000  # local model catalog context_window; includes input and output
        if type(token_cap) is not int or token_cap < self.max_request_reserve: raise ValueError('invalid token budget')
        self._prepaid = False
        self._card_replay = False
        self._decision_cell = False
        self._final_reserved = False
        self._final_shared_reserved = False
        self._final_mode = False
        self._final_used = False
        self.run_budget = run_budget
        self.postcheck_reservations = 0
        self.postcheck_unused = 0

    def budget_snapshot(self):
        episode_remaining = max(0, self.max_calls - self.attempt_count)
        run_remaining = self.run_budget.remaining() if self.run_budget is not None else None
        return {"episode_attempts_remaining": episode_remaining,
                "shared_run_attempts_remaining_snapshot": run_remaining,
                "note": "Includes the imminent planner call; concurrent calls may reduce the shared remainder."}

    @contextmanager
    def card_replay_budget_guard(self):
        if self._card_replay: raise RuntimeError("nested card replay guard")
        self._card_replay = True
        try: yield
        finally: self._card_replay = False

    def reserve_final_slot(self):
        """Burn a shared ledger reservation once; unused slots are never refunded."""
        if self._final_reserved: raise RuntimeError("final slot already reserved")
        if self.run_budget is not None:
            try: self.run_budget.reserve()
            except CallLimitReached as exc: raise RunBudgetExhausted(str(exc)) from exc
            self._final_shared_reserved = True
        self._final_reserved = True

    @contextmanager
    def final_decision_call(self):
        if not self._final_reserved or self._final_used or self._final_mode:
            raise RuntimeError("final slot unavailable")
        self._final_mode = True
        try: yield
        finally: self._final_mode = False

    @contextmanager
    def final_decision_budget_guard(self):
        if self._decision_cell: raise RuntimeError("nested decision cell guard")
        self._decision_cell = True
        try: yield
        finally: self._decision_cell = False

    def _check_card_headroom(self):
        if self._card_replay and self.attempt_count >= self.max_calls - 1:
            raise CardReplayBudgetExhausted("preserving one call for planner recovery")
        if self._decision_cell and self.attempt_count >= self.max_calls - 1:
            raise FinalDecisionBudgetExhausted("preserving one call for final decision")

    def _record_postcheck(self, event):
        with (self.directory / "postcheck_reservations.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"event": event, "time_ns": time.time_ns()}) + chr(10))
            handle.flush()
            os.fsync(handle.fileno())

    def reserve_postcheck(self):
        # A reservation is burned even if the action or verification fails.
        self._check_card_headroom()
        if self._prepaid: raise RuntimeError("postcheck already reserved")
        if self.attempt_count >= self.max_calls: raise BudgetExhausted("episode planner budget exhausted")
        if self.run_budget is not None:
            try: self.run_budget.reserve()
            except CallLimitReached as exc:
                if self._card_replay and self._final_shared_reserved:
                    raise CardReplayBudgetExhausted("shared ledger exhausted; final slot reserved") from exc
                if self._decision_cell and self._final_shared_reserved:
                    raise FinalDecisionBudgetExhausted("shared ledger exhausted; final slot reserved") from exc
                raise RunBudgetExhausted(str(exc)) from exc
        self._prepaid = True
        self.postcheck_reservations += 1
        self._record_postcheck("reserved")

    def discard_postcheck(self):
        if self._prepaid:
            self.postcheck_unused += 1
            if self.run_budget is None:
                self.attempt_count += 1
            self._record_postcheck("unused")
        self._prepaid = False

    def call(self, prompt, images, expected):
        if self.effort not in ('low','high'): raise ValueError('invalid planner effort')
        self._check_card_headroom()
        index = len(self.calls)
        call_dir = self.directory / f'call_{index:04d}'
        call_dir.mkdir()
        with (call_dir / 'model.json').open('x') as handle:
            json.dump({'model':getattr(self,'model','gpt-6.1-terra'),'effort':self.effort,'role':'acting'},handle,indent=2)
        paths = []
        for i, (name, image) in enumerate(images):
            path = call_dir / f'image_{i:02d}_{name}.png'
            frame = Image.fromarray(np.asarray(image, dtype=np.uint8))
            frame.thumbnail((256, 256))
            frame.save(path)
            paths.append(str(path.resolve()))
        (call_dir / 'prompt.txt').write_text(prompt, encoding='utf-8')
        attempts = []
        for attempt in range(4):
            was_prepaid = self._prepaid
            self._check_card_headroom()
            if self.attempt_count >= self.max_calls:
                raise BudgetExhausted('episode planner budget exhausted')
            if self.token_spent + self.max_request_reserve > self.token_cap:
                raise TokenBudgetExhausted('remaining non-cached token budget cannot safely cover another request')
            if self._final_mode:
                if not self._final_reserved or self._final_used or self._prepaid:
                    raise RuntimeError("final slot state mismatch")
                self._final_used = True
                self._final_shared_reserved = False
            elif self._prepaid:
                self._record_postcheck("used_for_attempt")
                self._prepaid = False
            elif self.run_budget is not None:
                try: self.run_budget.reserve()
                except CallLimitReached as exc:
                    if self._final_shared_reserved:
                        row = {'kind': expected, 'attempts': attempts, 'answer': None,
                               'note': 'shared ledger exhausted before request; final slot reserved'}
                        with (call_dir / 'result.json').open('x', encoding='utf-8') as handle:
                            json.dump(row, handle, indent=2)
                        self.calls.append(row)
                        if self._card_replay:
                            raise CardReplayBudgetExhausted("shared ledger exhausted; final slot reserved") from exc
                        raise FinalDecisionBudgetExhausted("shared ledger exhausted; final slot reserved") from exc
                    if attempts:
                        row = {'kind': expected, 'attempts': attempts, 'answer': None,
                               'note': 'shared ledger exhausted before retry'}
                        with (call_dir / 'result.json').open('x', encoding='utf-8') as handle:
                            json.dump(row, handle, indent=2)
                        self.calls.append(row)
                    raise RunBudgetExhausted(str(exc)) from exc
            self.attempt_count += 1
            flags = []
            for feature in ('shell_tool', 'unified_exec', 'apps', 'browser_use', 'browser_use_external',
                            'computer_use', 'multi_agent', 'view_image', 'image_generation', 'plugins', 'hooks', 'sleep_tool'):
                flags.extend(['--disable', feature])
            codex = [str(CODEX), '--model', getattr(self,'model','gpt-6.1-terra'), '-c', f'model_reasoning_effort={self.effort}',
                     '-c', 'web_search="disabled"', 'exec', '--skip-git-repo-check', '--ephemeral',
                     '--ignore-user-config', '--sandbox', 'read-only', '--json', *flags,
                     prompt + ('\nReturn only the required JSON object; do not use tools.' if attempt else '')]
            if paths: codex += ['-i', *paths]  # prompt must precede -i
            argv = ['/bin/bash', '-c', 'source "$1" || exit; shift; exec "$@"', 'rcharness-terra', str(CODEX_ENV), *codex]
            started = time.monotonic()
            stdout = stderr = ''
            usage = {}
            try:
                with tempfile.TemporaryDirectory(prefix='rcharness_planner_') as empty:
                    process = subprocess.Popen(argv, cwd=empty, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                               stderr=subprocess.PIPE, text=True, start_new_session=True)
                    try:
                        stdout, stderr = process.communicate(timeout=REQUEST_TIMEOUT_SECONDS)
                    except BaseException as exc:
                        # This session belongs exclusively to this invocation.
                        # Cell alarms and interrupts also require group cleanup.
                        try: os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError: pass
                        stdout, stderr = process.communicate()
                        if isinstance(exc, subprocess.TimeoutExpired):
                            raise subprocess.TimeoutExpired(argv, REQUEST_TIMEOUT_SECONDS, output=stdout, stderr=stderr) from exc
                        raise
                if process.returncode: raise RuntimeError(f'codex exited {process.returncode}')
                answer, usage = parse_events(stdout)
                if any(type(usage.get(k)) is not int or usage[k] < 0 for k in ('input_tokens', 'output_tokens')):
                    usage = {}  # Keep running under the call cap; missing usage is recorded.
                self.input_tokens += usage.get('input_tokens', 0)
                if not isinstance(answer, dict) or set(answer) != set(expected): raise ValueError('unexpected JSON fields')
                error = None
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
                if isinstance(exc, subprocess.TimeoutExpired):
                    stdout = exc.stdout.decode(errors='replace') if isinstance(exc.stdout, bytes) else (exc.stdout or '')
                    stderr = exc.stderr.decode(errors='replace') if isinstance(exc.stderr, bytes) else (exc.stderr or '')
                if isinstance(exc, MalformedPlannerAnswer):
                    usage = exc.usage
                    self.input_tokens += usage.get("input_tokens", 0) if type(usage.get("input_tokens")) is int else 0
                answer, error = None, f"{type(exc).__name__}: {exc}"
            elapsed = time.monotonic()-started
            (call_dir / f'attempt_{attempt}_stdout.jsonl').write_text(stdout, encoding='utf-8')
            (call_dir / f'attempt_{attempt}_stderr.txt').write_text(stderr, encoding='utf-8')
            attempts.append({'latency_seconds': elapsed, 'error': error, 'usage': usage})
            capacity_rejected = error is not None and _capacity_rejection(stdout, stderr)
            attempts[-1]['capacity_rejected'] = capacity_rejected
            if capacity_rejected and attempt < 3:
                # Only explicit capacity rejection is retryable with no usage.
                # If usage was reported, account for it before retrying.
                if usage:
                    keys = ('input_tokens', 'cached_input_tokens', 'output_tokens')
                    if not all(type(usage.get(k)) is int and usage[k] >= 0 for k in keys) or usage['cached_input_tokens'] > usage['input_tokens']:
                        raise TokenBudgetExhausted('invalid usage on capacity rejection')
                    self.token_spent = getattr(self, 'token_spent', 0) + usage['input_tokens'] - usage['cached_input_tokens'] + usage['output_tokens']
                    if getattr(self, 'token_cap', None) is not None and self.token_spent > self.token_cap:
                        raise TokenBudgetExhausted('token cap exceeded on capacity rejection')
                if len(attempts) >= 2 and attempts[-2].get('capacity_rejected'):
                    row = {'kind': expected, 'attempts': attempts, 'answer': None,
                           'note': 'two consecutive capacity rejections; stop for root-cause analysis'}
                    with (call_dir / 'result.json').open('x', encoding='utf-8') as handle:
                        json.dump(row, handle, indent=2)
                    with (call_dir / 'ROOT_CAUSE.md').open('x', encoding='utf-8') as handle:
                        handle.write('# Repeated model capacity rejection\n\n'
                                     'Two consecutive requests were rejected for capacity. '
                                     'The request was stopped; the preserved attempt stdout and stderr '
                                     'contain the available evidence. Inspect service capacity before retrying.\n')
                    self.calls.append(row)
                    raise PlannerInfrastructureFailure('two consecutive capacity rejections; stop and investigate')
                time.sleep((30, 60, 120)[attempt])
                continue
            cap = getattr(self, 'token_cap', None)
            if cap is not None:
                keys = ('input_tokens', 'cached_input_tokens', 'output_tokens')
                valid = all(type(usage.get(k)) is int and usage[k] >= 0 for k in keys)
                valid = valid and usage['cached_input_tokens'] <= usage['input_tokens']
                self.token_spent = getattr(self, 'token_spent', 0) + (usage['input_tokens'] - usage['cached_input_tokens'] + usage['output_tokens'] if valid else 0)
                if not valid or self.token_spent > cap:
                    row = {'kind': expected, 'attempts': attempts, 'answer': None}
                    (call_dir / 'result.json').write_text(json.dumps(row, indent=2), encoding='utf-8')
                    self.calls.append(row)
                    raise PlannerInfrastructureFailure('missing usage or request exceeded the token limit')
            if (error and error.startswith('TimeoutExpired:') and attempt == 0
                    and tuple(expected) == ('code',) and not self._final_mode and not was_prepaid
                    and signal.getitimer(signal.ITIMER_REAL)[0] == 0
                    and self.attempt_count < self.max_calls
                    and not ((self._card_replay or self._decision_cell)
                             and self.attempt_count >= self.max_calls - 1)):
                continue
            if error and not usage:
                row = {'kind': expected, 'attempts': attempts, 'answer': None}
                (call_dir / 'result.json').write_text(json.dumps(row, indent=2), encoding='utf-8')
                self.calls.append(row)
                raise PlannerInfrastructureFailure(f'planner request failed; stop and investigate: {error}')
            if answer is not None:
                row = {'kind': expected, 'attempts': attempts, 'answer': answer}
                (call_dir / 'result.json').write_text(json.dumps(row, indent=2), encoding='utf-8')
                self.calls.append(row)
                return answer
        row = {'kind': expected, 'attempts': attempts, 'answer': None}
        (call_dir / 'result.json').write_text(json.dumps(row, indent=2), encoding='utf-8')
        self.calls.append(row)
        raise PlannerInfrastructureFailure(f'two consecutive planner failures; stop and investigate {call_dir}')

    def point(self, camera, description, image):
        answer = self.call(f'Locate {description!r} in this {camera} robot camera image. '
                           'Return exactly JSON {"pixel":[x,y]} in 256x256 image pixels, origin top left. '
                           'If uncertain return {"pixel":null}. No tools.', [(camera, image)], ('pixel',))
        pixel = answer['pixel']
        if not isinstance(pixel, list) or len(pixel) != 2 or not all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x < 256 for x in pixel):
            raise PointUnavailable('grounder could not identify a valid pixel')
        return pixel

    def point_pair(self, description, left, right):
        # Both images are passed in one request to encourage correspondence.
        answer = self.call(f'Locate the same visible surface point of {description!r} in both images. '
                           'The first image is LEFT, the second is RIGHT. Return exactly JSON '
                           '{"left":[x,y],"right":[x,y]} in 256x256 pixels, origin top left. '
                           'If a view or correspondence is uncertain use null for that view. No tools.',
                           [("left", left), ("right", right)], ("left", "right"))
        return answer["left"], answer["right"]

    def check(self, question, images):
        answer = self.call('Answer the visual verification question only from the attached robot images: '
                           f'{question}\nReturn exactly JSON {{"yes":true or false,"reason":"short visual evidence"}}. '
                           'If uncertain answer false. No tools.', images, ('yes', 'reason'))
        if type(answer['yes']) is not bool or not isinstance(answer['reason'], str): raise ValueError('invalid visual check')
        return answer

    def check_tristate(self, question, images):
        answer = self.call("Judge only visible evidence in these current robot images: "
                           f"{question} Return exactly JSON with status confirmed, failed, or unknown "
                           "and a short reason. If uncertain or occluded use unknown. No tools.",
                           images, ("status", "reason"))
        if answer["status"] not in ("confirmed", "failed", "unknown") or not isinstance(answer["reason"], str):
            raise ValueError("invalid visual verification")
        return answer

    def metrics(self):
        attempts = [attempt for call in self.calls for attempt in call['attempts']]
        return {'final_slot_reserved': self._final_reserved, 'final_slot_used': self._final_used,
                'final_shared_slot_unused': self._final_shared_reserved,
                'postcheck_reservations': self.postcheck_reservations, 'postcheck_unused': self.postcheck_unused,
                'calls': len(self.calls), 'attempts': len(attempts),
                'input_tokens': sum(a['usage'].get('input_tokens', 0) for a in attempts),
                'cached_input_tokens': sum(a['usage'].get('cached_input_tokens', 0) for a in attempts),
                'output_tokens': sum(a['usage'].get('output_tokens', 0) for a in attempts),
                'non_cached_tokens': self.token_spent, 'non_cached_token_cap': self.token_cap,
                'request_token_reserve': self.max_request_reserve, 'call_cap': self.max_calls,
                'planner_seconds': sum(a['latency_seconds'] for a in attempts),
                'missing_usage_attempts': sum(not bool(a['usage']) for a in attempts)}


class FinalDecisionPlanner(Planner):
    """Agent planner with a reserved observation-based final decision."""
    reserve_final_decision = True
