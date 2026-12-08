"""Source-bound native-suite launch support; no reset selection or actor tuning.

A catalog row proves source/config presence, not native acceptance. Support-arm
qualification and fresh four-arm held-out registration remain separate gates.
"""
import ast,hashlib,json,re
from pathlib import Path
from pi05_agent_main_wave import ROOT

NATIVE_ROOT=ROOT/'agp_reproduction_20261029/RoboDojo'
LEGACY_TASKS={'stack_blocks','stack_bowls','pack_objects_into_box'}


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_task(task,reference,*,native_root=NATIVE_ROOT):
    if not isinstance(task,str) or not re.fullmatch('[A-Za-z][A-Za-z0-9_]*',task):raise ValueError('native task identifier required')
    if not isinstance(reference,dict) or set(reference)!={'path','sha256'}:raise ValueError('content-bound native task catalog required')
    p=Path(reference['path'])
    if sha(p)!=reference['sha256']:raise ValueError('native task catalog changed')
    catalog=json.loads(p.read_text());rows=[r for r in catalog.get('tasks',[]) if r.get('task')==task]
    if len(rows)!=1:raise ValueError('native task absent or duplicated in source catalog')
    row=rows[0];base=native_root/'task/RoboDojo'
    module=base/'tasks'/(task+'.py');config=base/'config'/(task+'.yml')
    for path,digest in ((module,row['module_sha256']),(config,row['task_config_sha256']),(base/'config/_task.yml',catalog['native_task_settings_sha256'])):
        if sha(path)!=digest:raise ValueError('native task source/config changed: '+path.name)
    if not any(isinstance(n,ast.ClassDef) and n.name==task for n in ast.parse(module.read_text()).body):raise ValueError('native matching task class absent')
    return dict(row,source_qualification_only=True,native_qualification_pending=True)


def make_suite_script(template,source,planner,run,layout,arm,run_id,plan_name,*,task,task_catalog,**kwargs):
    """Keep the existing launch path, substitute only a qualified native name.

    This helper does not open layouts, launch jobs, change native task settings,
    override horizons or relax held-out minimums. The caller registers a plan and
    separately binds the catalog proof and native run qualification.
    """
    validate_task(task,task_catalog)
    from pi05_physical_pair_wave import make_script
    text=make_script(template,source,planner,run,layout,arm,run_id,plan_name,task='stack_blocks',**kwargs)
    hooks=('--task stack_blocks ','task_name=stack_blocks ','--task_name stack_blocks ')
    if any(text.count(h)!=1 for h in hooks):raise ValueError('suite task substitution hook changed')
    for hook in hooks:text=text.replace(hook,hook.replace('stack_blocks',task))
    return text
