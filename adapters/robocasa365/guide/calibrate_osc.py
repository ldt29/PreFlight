"""DEV-only one-step OSC calibration against recorded policy actions/proprio."""
import argparse,json
from pathlib import Path
import numpy as np

def pairs(rows,base_tolerance=.002):
    x=[];y=[]
    for prev,cur in zip(rows,rows[1:]):
        if cur['step']!=prev['step']+1 or prev['phase']!='native' or cur['phase']!='native':continue
        base=np.asarray(cur['base'],float)-np.asarray(prev['base'],float)
        if np.linalg.norm(base)>base_tolerance:continue
        action=np.asarray(cur['action'],float);start=np.asarray(prev['ee'],float);end=np.asarray(cur['ee'],float)
        if action.shape[0]<12 or start.shape!=(3,) or end.shape!=(3,) or not np.isfinite(action).all():raise ValueError('invalid policy trace')
        x.append(np.clip(action[:3],-1,1)*.05);y.append(end-start)
    if len(x)<4:raise ValueError('insufficient stationary-base samples')
    return np.asarray(x),np.asarray(y)

def evaluate(rows):
    x,y=pairs(rows);split=len(x)//2;den=float((x[:split]**2).sum())
    if den<=1e-12:raise ValueError('no informative calibration commands')
    gain=float(np.clip((x[:split]*y[:split]).sum()/den,0,1));test_x=x[split:];test_y=y[split:]
    err=np.linalg.norm(gain*test_x-test_y,axis=1);zero=np.linalg.norm(test_y,axis=1)
    return {'samples':len(x),'train_samples':split,'test_samples':len(err),'gain':gain,'test_mean_error_m':float(err.mean()),'test_p95_error_m':float(np.quantile(err,.95)),'zero_motion_test_mean_error_m':float(zero.mean()),'qualification':'One-step nominal delta fit; excludes base movement and does not validate multistep, contacts or target geometry.'}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--trace',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    trace=a.trace.resolve();root=trace.parents[2]
    if trace.name!='step_trace.jsonl' or 'heldout' in str(root).lower():raise ValueError('DEV trace required')
    score=json.loads((root/'development/result.json').read_text());prov=json.loads((root/'provenance.json').read_text());term=json.loads((root/'TERMINAL.json').read_text())
    if score.get('role')!='dev' or prov.get('role')!='dev' or term.get('status')!='PASS':raise ValueError('completed DEV provenance required')
    rows=[json.loads(s) for s in trace.read_text().splitlines()];out=evaluate(rows);out.update(role='dev_only',task=score['task'],seed=score['seed'],source_commit=prov['commit'],source_trace=str(trace))
    with a.output.open('x') as f:json.dump(out,f,indent=2)
