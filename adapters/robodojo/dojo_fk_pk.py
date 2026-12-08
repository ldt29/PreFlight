"""Differentiable X5 URDF FK via pytorch_kinematics in arm base coordinates."""
import numpy as np
import torch
from dojo_fk import URDF

class X5PKPath:
    def __init__(self, unnormalize, arm='left', urdf=URDF, tcp_offset=.145, device='cpu'):
        import pytorch_kinematics as pk
        if arm not in ('left','right'):raise ValueError('invalid arm')
        self.offset=0 if arm=='left' else 7;self.tcp_offset=tcp_offset
        zero=np.zeros((1,14),np.float32);self.bias=np.asarray(unnormalize(zero))[0]
        self.matrix=np.asarray(unnormalize(np.eye(14,dtype=np.float32)))-self.bias
        probe=np.linspace(-.83,.71,14,dtype=np.float32)[None,:]
        if not np.allclose(unnormalize(probe),probe@self.matrix+self.bias,atol=1e-5,rtol=1e-5):raise ValueError('non-affine action transform')
        self.chain=pk.build_serial_chain_from_urdf(urdf.read_bytes(),end_link_name='link6',root_link_name='base_link').to(dtype=torch.float32,device=device)
        if self.chain.get_joint_parameter_names()!=[f'joint{i}' for i in range(1,7)]:raise ValueError('unexpected joint order')
        self.device=torch.device(device)
        if self.device.type == 'cuda' and self.device.index is None:
            self.device=torch.device('cuda',torch.cuda.current_device())

    def transforms(self, q):
        if q.device!=self.device:raise ValueError('chain and actions must be on the same device')
        shape=q.shape[:-1]
        return self.chain.forward_kinematics(q.reshape(-1,6).float(),end_only=True).get_matrix().reshape(*shape,4,4)

    def __call__(self, normalized):
        x=normalized.float();M=torch.as_tensor(self.matrix,device=x.device,dtype=x.dtype);b=torch.as_tensor(self.bias,device=x.device,dtype=x.dtype)
        q=(x@M+b)[...,self.offset:self.offset+6];T=self.transforms(q)
        return T[...,:3,3]+self.tcp_offset*T[...,:3,0]
