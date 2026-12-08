"""Metadata-only validation for one frozen task across native eval-seed groups.

This does not select, read, generate or launch fresh layouts. A parent cohort
fixes every reset key and four-arm order before any child can use the exception
to the single-group minimum. Parent freshness still needs the completed bound
exposure audit and post-freeze registration; no boundary exception is inferred.
"""
import re
from pathlib import Path
from pi05_holdout_registration import ARMS,TASKS,read_bound,timestamp,task_scope


def validate_cohort(cohort, *, actor_commit=None):
    if cohort.get('split')!='HELD_OUT' or cohort.get('benchmark')!='dojo' or cohort.get('kind')!='frozen_task_multiseed_cohort_v1':
        raise ValueError('explicit frozen heldout task cohort required')
    if not re.fullmatch('[A-Za-z0-9_]+',cohort.get('cohort_id','')):
        raise ValueError('safe unique cohort id required')
    tasks=cohort.get('tasks')
    task=task_scope(tasks,cohort);freeze=read_bound(cohort.get('freeze_manifest'));revision=freeze.get('actor_commit','')
    task_scope(tasks,cohort,freeze)
    if not re.fullmatch('[0-9a-f]{40}',revision)or cohort.get('frozen_actor_commit')!=revision or(actor_commit is not None and actor_commit!=revision):
        raise ValueError('cohort frozen actor mismatch')
    if freeze.get('benchmark')!='dojo' or task not in freeze.get('tasks',[]) or freeze.get('core_policy')!='one frozen core and prompt across tasks':
        raise ValueError('common frozen benchmark core required')
    # Same provenance checks as a single-seed plan, without opening layouts.
    import hashlib
    for key in ('dependencies','assets_and_weights','prompts_and_config'):
        ref=freeze.get(key)
        if not isinstance(ref,dict)or not re.fullmatch('[0-9a-f]{64}',ref.get('sha256',''))or hashlib.sha256(Path(ref['path']).read_bytes()).hexdigest()!=ref['sha256']:
            raise ValueError('cohort frozen provenance changed: '+key)
    if timestamp(cohort['registered_at'])<=timestamp(freeze['frozen_at']):
        raise ValueError('register cohort after actor freeze')
    registry=read_bound(cohort.get('tuning_registry'))
    if registry.get('benchmark')!='dojo'or registry.get('audit_complete')is not True:
        raise ValueError('completed exposure audit required for cohort')
    exposed=registry['exposed_resets']
    if any(not re.fullmatch('[0-9a-f]{64}',r.get('layout_sha256')or'')for r in exposed):
        raise ValueError('exposed content hashes required for cohort')
    excluded_keys={(r['task'],r['eval_seed'],r['layout_index'])for r in exposed}
    excluded_bytes={(r['task'],r['layout_sha256'])for r in exposed}
    rows=cohort.get('layouts')
    if not isinstance(rows,list)or len(rows)<30:
        raise ValueError('at least30 fixed task resets required across cohort')
    keys=set();paths=set();hashes=set()
    for row in rows:
        seed,index=row.get('eval_seed'),row.get('layout_index');h=row.get('sha256','')
        if type(seed)is not int or seed<0 or type(index)is not int or index<0 or not re.fullmatch('[0-9a-f]{64}',h):
            raise ValueError('native reset key and content hash required')
        key=(task,seed,index);path=str(Path(row['path']).resolve())
        if key in keys or path in paths or h in hashes:
            raise ValueError('duplicate cohort reset/path/content')
        if key in excluded_keys or(task,h)in excluded_bytes:
            raise ValueError('cohort overlaps tuning exposure')
        order=row.get('order')
        if not isinstance(order,list)or len(order)!=4 or set(order)!=ARMS:
            raise ValueError('fixed four-arm order for every cohort reset required')
        keys.add(key);paths.add(path);hashes.add(h)
    return rows


def validate_child(plan, *, actor_commit=None):
    """Only a complete exact projection gets a below30 group allowance."""
    cohort=read_bound(plan['task_cohort']);rows=validate_cohort(cohort,actor_commit=actor_commit)
    for key in ('tasks','frozen_actor_commit','freeze_manifest','tuning_registry','native_task_catalog'):
        if plan.get(key)!=cohort.get(key):raise ValueError('child/cohort mismatch: '+key)
    if timestamp(plan['registered_at'])<timestamp(cohort['registered_at']):
        raise ValueError('child registered before cohort')
    seed=plan.get('native_eval_seed');part=[r for r in rows if r['eval_seed']==seed]
    expected=[{k:r[k]for k in ('layout_index','path','sha256')}for r in part]
    if not part or plan.get('layout_files')!=expected or set(plan.get('held_out_seeds',[]))!={r['layout_index']for r in part}:
        raise ValueError('child must contain the entire fixed native-seed projection')
    return part


def validate_orders(plan,protocol):
    if 'task_cohort'not in plan:return
    rows=validate_child(plan,actor_commit=plan.get('frozen_actor_commit'))
    expected={r['layout_index']:r['order']for r in rows}
    actual={b['layout']:b['order']for b in protocol['blocks']}
    if len(actual)!=len(protocol['blocks'])or actual!=expected:
        raise ValueError('child protocol changes fixed cohort assignment/order')
