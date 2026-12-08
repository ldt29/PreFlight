"""Differentiable public X5 URDF chain, in the requested arm's base frame."""
import os
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import torch
from scipy.spatial.transform import Rotation

URDF=Path(os.environ.get('MG_URDF', os.environ.get('ROBODOJO_URDF', 'Assets/Robots/x5/X5A.urdf')))

class X5Path:
    def __init__(self, unnormalize, arm='left', urdf=URDF, tcp_offset=.145):
        if arm not in ('left','right'):raise ValueError('invalid arm')
        self.arm=arm; self.offset=0 if arm=='left' else 7; self.tcp_offset=tcp_offset
        # Establish the actual deployment processor's affine inverse, including masks.
        zero=np.zeros((1,14),dtype=np.float32);self.bias=np.asarray(unnormalize(zero))[0]
        eye=np.eye(14,dtype=np.float32);mat=np.asarray(unnormalize(eye))-self.bias
        probe=np.linspace(-.83,.71,14,dtype=np.float32)[None,:]
        if not np.allclose(unnormalize(probe),probe@mat+self.bias,atol=1e-5,rtol=1e-5):raise ValueError('non-affine normalization: supply its exact differentiable inverse')
        self.matrix=mat
        root=ET.parse(urdf).getroot();self.joints=[]
        for i in range(1,7):
            j=root.find("joint[@name='joint%d']"%i)
            if j is None or j.get('type')!='revolute':raise ValueError('unexpected X5 joint chain')
            o=j.find('origin');axis=j.find('axis');xyz=np.fromstring(o.get('xyz','0 0 0'),sep=' ');rpy=np.fromstring(o.get('rpy','0 0 0'),sep=' ')
            a=np.fromstring(axis.get('xyz'),sep=' ');a=a/np.linalg.norm(a)
            self.joints.append((xyz,Rotation.from_euler('xyz',rpy).as_matrix(),a))

    def __call__(self, normalized):
        # Compute FK in float32 even when the model head uses bfloat16.
        x=normalized.float();matrix=torch.as_tensor(self.matrix,device=x.device,dtype=x.dtype);bias=torch.as_tensor(self.bias,device=x.device,dtype=x.dtype)
        joints=(x@matrix+bias)[...,self.offset:self.offset+6]
        shape=joints.shape[:-1]; eye=torch.eye(3,device=x.device,dtype=x.dtype).expand(*shape,3,3)
        R=eye; p=torch.zeros((*shape,3),device=x.device,dtype=x.dtype)
        for i,(xyz,rot,axis) in enumerate(self.joints):
            tr=torch.as_tensor(xyz,device=x.device,dtype=x.dtype);fixed=torch.as_tensor(rot,device=x.device,dtype=x.dtype)
            p=p+torch.einsum('...ij,j->...i',R,tr);R=R@fixed
            a=torch.as_tensor(axis,device=x.device,dtype=x.dtype); ax,ay,az=a.unbind()
            zero=ax*0; K=torch.stack([zero,-az,ay,az,zero,-ax,-ay,ax,zero]).reshape(3,3)
            theta=joints[...,i,None,None];R=R@(eye+torch.sin(theta)*K+(1-torch.cos(theta))*(K@K))
        return p+self.tcp_offset*R[..., :,0]
