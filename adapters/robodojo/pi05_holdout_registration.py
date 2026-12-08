"""Validate frozen held-out registration before reading any held-out layout.

The tuning registry is an explicit audit declaration, not an automatic proof
that no earlier session inspected a seed. This module never launches episodes.
"""
import datetime
import hashlib
import json
import re
from pathlib import Path

ARMS = {'baseline', 'observation_guidance', 'candidate_no_feedback', 'agent'}
TASKS = {'stack_blocks', 'stack_bowls', 'pack_objects_into_box'}


def task_scope(tasks, metadata, freeze=None):
    """Admit a native source-bound name; never claim runtime qualification.

    Existing three tasks preserve their prior path. Other suite tasks require
    the exact public source/config catalogue also bound in the frozen manifest.
    No layout or evaluator state is opened by this metadata check.
    """
    if not isinstance(tasks,list) or len(tasks)!=1 or not isinstance(tasks[0],str):
        raise ValueError('one registered task required')
    task=tasks[0]
    if task not in TASKS:
        from pi05_suite_task import validate_task
        ref=metadata.get('native_task_catalog')
        validate_task(task,ref)
        if freeze is not None and freeze.get('native_task_catalog')!=ref:
            raise ValueError('native task catalogue differs from common freeze')
    return task


def read_bound(reference):
    if not isinstance(reference, dict) or set(reference) != {'path', 'sha256'}:
        raise ValueError('content-bound reference required')
    raw = Path(reference['path']).read_bytes()
    if hashlib.sha256(raw).hexdigest() != reference['sha256']:
        raise ValueError('referenced manifest changed')
    return json.loads(raw)


def timestamp(value):
    result = datetime.datetime.fromisoformat(value)
    if result.tzinfo is None:
        raise ValueError('timestamp must include timezone')
    return result


def validate(plan, *, actor_commit=None):
    """Check metadata and seed disjointness without opening layout files."""
    if plan.get('split') != 'HELD_OUT' or plan.get('benchmark') != 'dojo':
        raise ValueError('explicit Dojo held-out split required')
    task = task_scope(plan.get('tasks'),plan)
    seed = plan.get('native_eval_seed')
    indices = plan.get('held_out_seeds', [])
    minimum = 30
    if 'task_cohort' in plan:
        from pi05_heldout_cohort import validate_child
        validate_child(plan, actor_commit=actor_commit)
        minimum = 1
    if type(seed) is not int or seed < 0 or len(indices) < minimum or any(type(i) is not int or i < 0 for i in indices) or len(set(indices)) != len(indices):
        raise ValueError('at least30 distinct held-out resets required')
    if len(plan.get('arms', [])) != 4 or set(plan['arms']) != ARMS:
        raise ValueError('all four frozen arms required')
    freeze = read_bound(plan.get('freeze_manifest'))
    task_scope(plan['tasks'],plan,freeze)
    revision = freeze.get('actor_commit', '')
    if not re.fullmatch('[0-9a-f]{40}', revision) or plan.get('frozen_actor_commit') != revision or (actor_commit is not None and actor_commit != revision):
        raise ValueError('frozen actor revision mismatch')
    if freeze.get('benchmark') != 'dojo' or task not in freeze.get('tasks', []) or freeze.get('core_policy') != 'one frozen core and prompt across tasks':
        raise ValueError('common frozen benchmark core required')
    for key in ('dependencies', 'assets_and_weights', 'prompts_and_config'):
        reference = freeze.get(key)
        if not isinstance(reference, dict) or not re.fullmatch('[0-9a-f]{64}', reference.get('sha256', '')):
            raise ValueError('missing frozen provenance: ' + key)
        # Verify bytes without interpreting potentially machine-specific schemas.
        if hashlib.sha256(Path(reference['path']).read_bytes()).hexdigest() != reference['sha256']:
            raise ValueError('frozen provenance changed: ' + key)
    if timestamp(plan['registered_at']) <= timestamp(freeze['frozen_at']):
        raise ValueError('register fresh resets after freezing the actor')
    registry = read_bound(plan.get('tuning_registry'))
    if registry.get('benchmark') != 'dojo' or registry.get('audit_complete') is not True:
        raise ValueError('explicit completed tuning-exposure audit required')
    if any(not re.fullmatch('[0-9a-f]{64}', r.get('layout_sha256') or '') for r in registry['exposed_resets']):
        raise ValueError('audited exposed layout content hashes required')
    exposed = {(r['task'], r['eval_seed'], r['layout_index']) for r in registry['exposed_resets']}
    if any((task, seed, i) in exposed for i in indices):
        raise ValueError('held-out reset overlaps recorded tuning exposure')
    rows = plan.get('layout_files', [])
    if len(rows) != len(indices) or {r.get('layout_index') for r in rows} != set(indices):
        raise ValueError('one content registration per held-out reset required')
    paths = [str(Path(r['path']).resolve()) for r in rows]
    if len(set(paths)) != len(paths) or any(not re.fullmatch('[0-9a-f]{64}', r.get('sha256', '')) for r in rows):
        raise ValueError('unique content-bound layout files required')
    exposed_content = {(r['task'], r['layout_sha256']) for r in registry['exposed_resets']}
    if any((task, r['sha256']) in exposed_content for r in rows):
        raise ValueError('held-out layout content duplicates tuning exposure under another ID')
    if len({r['sha256'] for r in rows}) != len(rows):
        raise ValueError('duplicate held-out layout content under different IDs')
    return rows


def verify_layout_bytes(plan, *, actor_commit=None):
    """Only after metadata checks, read the registered held-out layouts."""
    rows = validate(plan, actor_commit=actor_commit)
    for row in rows:
        if hashlib.sha256(Path(row['path']).read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('held-out layout changed')
    return rows
