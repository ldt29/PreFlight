"""Compare reset-only robot proprioception with URDF base-to-link6 FK."""
import argparse,json,os
from pathlib import Path
import numpy as np
from pi05_x5_fk import load_chain,link6_in_base

def pose_matrix(pose):
    p=np.asarray(pose,dtype=float)
    if p.shape!=(7,) or not np.isfinite(p).all():raise ValueError('invalid pose')
    q=p[3:];n=np.linalg.norm(q)
    if n<1e-8:raise ValueError('zero quaternion')
    w,x,y,z=q/n
    r=np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)], [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)], [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
    t=np.eye(4);t[:3,:3]=r;t[:3,3]=p[:3];return t

def compare(record,chain):
    root=pose_matrix(record['root_world_wxyz']);actual=pose_matrix(record['link_world_wxyz'])
    predicted=root@np.asarray(link6_in_base(record['joints'],chain),dtype=float)
    cos=np.clip((np.trace(predicted[:3,:3].T@actual[:3,:3])-1)/2,-1,1)
    return {'arm':record['name'],'position_error_m':float(np.linalg.norm(predicted[:3,3]-actual[:3,3])),
            'rotation_error_rad':float(np.arccos(cos)),'root_is_assumed_base_link':True}

def main():
    p=argparse.ArgumentParser();p.add_argument('--capture',type=Path,required=True);p.add_argument('--urdf',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    cap=json.loads(a.capture.read_text());chain=load_chain(a.urdf)
    if cap['environment_actions']!=0 or len(cap['records'])!=2:raise ValueError('unexpected capture')
    result={'scope':'reset-only, world root assumed URDF base_link; no task objects or control', 'arms':[compare(r,chain) for r in cap['records']]}
    with a.output.open('x') as f:json.dump(result,f,indent=2,allow_nan=False)
    print(json.dumps(result))
if __name__=='__main__':main()
