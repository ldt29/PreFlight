"""Read-only verification of native RoboDojo DEV layout registration."""
import hashlib,json,os
from pathlib import Path

def validate_layout(plan_path,eval_seed,layout_index,arm):
 p=Path(plan_path);plan=json.loads(p.read_text())
 if plan.get('split')=='HELD_OUT':
  from pi05_holdout_registration import validate
  revision=os.environ.get('MG_EVAL_ACTOR_COMMIT')
  if revision is None:raise ValueError('missing frozen actor revision')
  rows=validate(plan,actor_commit=revision)
  if plan['native_eval_seed']!=eval_seed or type(layout_index) is not int or layout_index not in plan['held_out_seeds'] or arm not in plan['arms']:raise ValueError('held-out reset or arm not registered')
  row=next(r for r in rows if r['layout_index']==layout_index)
  if hashlib.sha256(Path(row['path']).read_bytes()).hexdigest()!=row['sha256']:raise ValueError('held-out layout content changed')
  return row
 if plan.get('split')!='DEV' or plan.get('benchmark')!='dojo' or plan.get('native_eval_seed')!=eval_seed:
  raise ValueError('invalid benchmark split or eval seed')
 if type(layout_index) is not int or layout_index not in plan.get('dev_seeds',[]) or arm not in plan.get('arms',[]):
  raise ValueError('layout or arm not registered')
 matches=[x for x in plan.get('layout_files',[]) if x.get('layout_index')==layout_index]
 if len(matches)!=1:raise ValueError('missing or duplicate layout registration')
 row=matches[0];path=Path(row['path']); digest=hashlib.sha256(path.read_bytes()).hexdigest()
 if digest!=row.get('sha256'):raise ValueError('layout content changed')
 return row
