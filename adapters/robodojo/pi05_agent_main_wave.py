"""Register and queue native-layout RoboDojo DEV tuning episodes."""
import argparse,hashlib,json,os,re,shutil,subprocess
from pathlib import Path
ROOT=Path(os.environ.get('PREFLIGHT_WORKSPACE_ROOT', '.'))
OLD=os.environ.get('PREFLIGHT_DOJO_TEMPLATE_DIR', '$B/robodojo_template')
QUEUES=tuple(q for q in os.environ.get('PREFLIGHT_WORKER_QUEUES', 'worker-0').split(',') if q)
ARMS=('baseline','observation_guidance','candidate_no_feedback','agent')

def baseline_three_gpu_script(script):
 old='IFS=, read -r POLICY_GPU SIM_GPU QWEN_GPU PLAN_GPU <<< "$CUDA_VISIBLE_DEVICES"'
 if script.count('#GPUS=4')!=1 or script.count(old)!=1:raise ValueError('unexpected baseline GPU template')
 return script.replace('#GPUS=4','#GPUS=3').replace(old,'IFS=, read -r POLICY_GPU SIM_GPU PLAN_GPU <<< "$CUDA_VISIBLE_DEVICES"\nQWEN_GPU=$POLICY_GPU')

def agent_three_gpu_script(script):
 old='IFS=, read -r POLICY_GPU SIM_GPU QWEN_GPU PLAN_GPU <<< "$CUDA_VISIBLE_DEVICES"'
 if script.count('#GPUS=4')!=1 or script.count(old)!=1:raise ValueError('unexpected agent GPU template')
 return script.replace('#GPUS=4','#GPUS=3').replace(old,'IFS=, read -r POLICY_GPU SIM_GPU PLAN_GPU <<< "$CUDA_VISIBLE_DEVICES"\nQWEN_GPU=$PLAN_GPU')

def registrations(plan,arms,dynamic_roles=False):
 seeds=plan.get('dev_seeds',[])
 if plan.get('split')!='DEV' or plan.get('benchmark')!='dojo' or plan.get('native_eval_seed')!=2 or len(seeds)!=10 or len(set(seeds))!=10:raise ValueError('invalid Dojo DEV plan')
 from pi05_holdout_registration import task_scope
 task_scope(plan.get('tasks'),plan)
 if not arms or any(a not in ARMS for a in arms):raise ValueError('invalid arms')
 if any(a not in plan.get('arms',[]) for a in arms):raise ValueError('arm not registered in plan')
 if plan['tasks']!=['stack_bowls'] and any(a!='baseline' for a in arms) and not dynamic_roles:raise ValueError('non-stack-bowls agent requires task-agnostic dynamic roles')
 rows={r['layout_index']:r for r in plan.get('layout_files',[])}
 if set(rows)!=set(seeds):raise ValueError('layout registration incomplete')
 for r in rows.values():
  if hashlib.sha256(Path(r['path']).read_bytes()).hexdigest()!=r['sha256']:raise ValueError('layout changed')
 return [(rows[s],arm) for s in seeds for arm in arms]

def main():
 p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);p.add_argument('--arms',nargs='+',choices=ARMS,required=True);p.add_argument('--plan',default='agent_main_dev_seed_plan_20261109.json');p.add_argument('--version',default='001');p.add_argument('--max-queued-per-host',type=int,default=0);p.add_argument('--dynamic-roles',action='store_true');p.add_argument('--baseline-three-gpu',action='store_true');p.add_argument('--agent-three-gpu',action='store_true');p.add_argument('--runtime-rev');p.add_argument('--select-layouts',nargs='+',type=int);p.add_argument('--render-aa',choices=('default','off','reduced_effects','reduced_no_dither'),default='default');p.add_argument('--hold-all',action='store_true');a=p.parse_args();w=Path(__file__).resolve().parent
 if Path(a.plan).name!=a.plan or not re.fullmatch('[A-Za-z0-9_]+',a.version):raise ValueError('invalid plan or version')
 if a.max_queued_per_host<0:raise ValueError('invalid host limit')
 if a.baseline_three_gpu and a.arms!=['baseline']:raise ValueError('three GPU mode is baseline only')
 if a.agent_three_gpu and (a.arms!=['agent'] or a.baseline_three_gpu):raise ValueError('agent three GPU mode requires only the agent arm')
 if subprocess.check_output(['git','status','--porcelain'],cwd=w,text=True).strip():raise ValueError('source must be clean')
 launcher_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=w,text=True).strip();commit=subprocess.check_output(['git','rev-parse','--verify',(a.runtime_rev or 'HEAD')+'^{commit}'],cwd=w,text=True).strip();name=a.plan;raw=subprocess.check_output(['git','show',commit+':'+name],cwd=w)
 if raw!=(w/name).read_bytes():raise ValueError('plan must be committed')
 if a.render_aa!='default':
  client=subprocess.check_output(['git','show',commit+':pi05_agent_main_dev_client.py'],cwd=w)
  if b'apply_render_config' not in client:raise ValueError('runtime cannot enforce requested render mode')
  render_source=subprocess.check_output(['git','show',commit+':pi05_render_config.py'],cwd=w)
  if a.render_aa.encode() not in render_source:raise ValueError('runtime does not support requested render mode')
 plan=json.loads(raw);jobs=registrations(plan,a.arms,a.dynamic_roles)
 if a.select_layouts:
  if len(set(a.select_layouts))!=len(a.select_layouts) or not set(a.select_layouts)<=set(plan['dev_seeds']):raise ValueError('invalid layout selection')
  jobs=[(row,arm) for row,arm in jobs if row['layout_index'] in a.select_layouts]
 service=ROOT/'models_3d/agent_main_agp_service_no_age_20261109_001';service_commit=subprocess.check_output(['git','rev-parse','a3b8e34'],cwd=service,text=True).strip();a.output.mkdir(parents=True,exist_ok=False)
 def archive(repo,rev,name):
  out=a.output/name;out.mkdir();proc=subprocess.Popen(['git','archive',rev],cwd=repo,stdout=subprocess.PIPE);subprocess.run(['tar','-xf','-','-C',str(out)],stdin=proc.stdout,check=True)
  if proc.wait():raise RuntimeError('archive failed')
  return out
 source=archive(w,commit,'locked_guide');planner=archive(service,service_commit,'locked_service');template=(source/'pi05_agent_main_wave_template.sh').read_text();staged=[];plan_sha=hashlib.sha256(raw).hexdigest()
 for i,(layout,arm) in enumerate(jobs):
  task=plan['tasks'][0];idx=layout['layout_index'];run=a.output/'jobs'/str(idx)/arm;run.mkdir(parents=True,exist_ok=False);runid=f'agent_main_dojo_{task}_layout{idx}_{arm}_{a.version}';name=f'0000_p1_{runid}.sh';q=QUEUES[i%3]
  s=template.replace('S='+OLD,'S='+str(run)).replace('W=$S/locked_guide','W='+str(source)).replace('PS=$S/locked_service','PS='+str(planner))
  s=s.replace('CACHE_ROOT="$B/isaac_cache_shared"','CACHE_ROOT="$S/isaac_cache"')
  s=s.replace('for mode in agent; do',f'export MG_REGISTERED_PLAN="{source}/{a.plan}" MG_DEV_LAYOUT={idx} MG_RENDER_AA={a.render_aa}\nfor mode in {arm}; do')
  s=s.replace('if [ "$mode" = agent ]; then','if [ "$mode" != baseline ]; then')
  if a.dynamic_roles:s=s.replace("export MG_OBJECT_ROLE='source bowl' MG_DESTINATION_ROLE='destination bowl'",'unset MG_OBJECT_ROLE MG_DESTINATION_ROLE MG_MULTI_OBJECT\nexport MG_DYNAMIC_ROLES=1')
  if a.baseline_three_gpu:s=baseline_three_gpu_script(s)
  if a.agent_three_gpu:s=agent_three_gpu_script(s)
  s=s.replace('$S/runtime_server.py','$W/pi05_agent_main_dev_server.py').replace('$S/runtime_client_seed2_layout13.py','$W/pi05_agent_main_dev_client.py')
  if task!='stack_bowls':
   s=s.replace("export MG_OBJECT_ROLE='source bowl' MG_DESTINATION_ROLE='destination bowl'",'unset MG_OBJECT_ROLE MG_DESTINATION_ROLE')
   s=s.replace('--task stack_bowls ',f'--task {task} ').replace('task_name=stack_bowls ',f'task_name={task} ').replace('--task_name stack_bowls ',f'--task_name {task} ')
  s=s.replace('agent_main_dojo_no_age_${mode}_20261109_001',runid).replace('agent_main_dojo_no_age001_$mode',runid)
  s=s.replace('assert json.load(open(sys.argv[1]))["layout_id"]==13','import os; assert json.load(open(sys.argv[1]))["layout_id"]==int(os.environ["MG_DEV_LAYOUT"])')
  if OLD in s or 'runtime_client_seed2_layout13.py' in s or '==13' in s or f'MG_DEV_LAYOUT={idx}' not in s or f'for mode in {arm}; do' not in s:raise ValueError('incomplete job substitution')
  job=run/name;job.write_text(s);subprocess.run(['bash','-n',str(job)],check=True)
  with (run/'registration.json').open('x') as f:json.dump({'run_id':runid,'split':'DEV tuning','task':task,'eval_seed':2,'layout':layout,'arm':arm,'commit':commit,'launcher_commit':launcher_commit,'planner_commit':service_commit,'plan_sha256':plan_sha,'dynamic_roles':a.dynamic_roles,'gpu_allocation':3 if (a.baseline_three_gpu or a.agent_three_gpu) else 4,'agent_shared_ground_planner_gpu':a.agent_three_gpu,'render_aa':a.render_aa,'age_guard':'none; telemetry only','queue':q,'scope':'layout bytes and source commits pinned; other assets and model content manifests are being captured separately','job_sha256':hashlib.sha256(s.encode()).hexdigest()},f,indent=2)
  staged.append((job,ROOT/'lead_jobq'/q/'pending'/name))
 with (a.output/'wave_registration.json').open('x') as f:json.dump({'split':'DEV tuning','task':plan['tasks'][0],'jobs':len(staged),'arms':a.arms,'commit':commit,'launcher_commit':launcher_commit,'planner_commit':service_commit,'plan_sha256':plan_sha,'scope':'measure baseline on ten registered layouts first'},f,indent=2)
 queued=0;counts={}
 for job,dest in staged:
  host=dest.parent.parent;count=counts.get(host,0);counts[host]=count+1
  if a.hold_all or (a.max_queued_per_host and count>=a.max_queued_per_host):
   held=host/('held_agent_main_dojo_'+a.version);held.mkdir(exist_ok=True);dest=held/dest.name
  else:queued+=1
  if dest.exists():raise FileExistsError(dest)
  tmp=job.with_suffix('.queue');shutil.copyfile(job,tmp);os.link(tmp,dest)
 print(json.dumps({'registered':len(staged),'queued':queued,'held':len(staged)-queued,'output':str(a.output)}),flush=True)
if __name__=='__main__':main()
