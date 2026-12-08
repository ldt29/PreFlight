"""RoboTwin EEF checkpoint's padded normalized arm features."""
import torch
import numpy as np

class LingBotGeometry:
    def __init__(self, feature_transform, arm, horizon=50):
        if arm not in ('left','right'): raise ValueError('invalid arm')
        self.arm = arm
        self.horizon = horizon
        info=feature_transform.feature_config
        offset=0
        for name in info.joints:
            if name=='arm.position': break
            offset+=info.joints_max_dim[name]
        else: raise ValueError('arm.position missing')
        self.offset=offset+(0 if arm=='left' else 7)
        norm=feature_transform.normalizer
        key='action.arm.position'
        stats={k: np.asarray(v) for k,v in norm.norm_stats[key].items()}
        kind=norm.norm_type[key]
        sl=slice(0,7) if arm=='left' else slice(7,14)
        if kind=='bounds_99':
            self.scale=(stats['q99'][sl]-stats['q01'][sl]+1e-6)/2
            self.bias=stats['q01'][sl]+self.scale
        elif kind=='meanstd':
            self.scale=stats['std'][sl]+1e-6;self.bias=stats['mean'][sl]
        elif kind=='identity':
            self.scale=[1.]*7;self.bias=[0.]*7
        else: raise ValueError('unsupported normalization')

    def physical(self, chunk):
        v=chunk[..., :self.horizon,self.offset:self.offset+7]
        scale=torch.as_tensor(self.scale,device=v.device,dtype=v.dtype)
        bias=torch.as_tensor(self.bias,device=v.device,dtype=v.dtype)
        return v*scale+bias

    def path(self, chunk):
        pose=self.physical(chunk)
        q=pose[...,3:7]
        q=q / torch.linalg.vector_norm(q,dim=-1,keepdim=True).clamp_min(1e-8)
        w,x,y,z=q.unbind(-1)
        direction=torch.stack((1-2*(y*y+z*z),2*(x*y+w*z),2*(x*z-w*y)),dim=-1)
        return pose[...,:3]+.12*direction

    def waypoint(self, shape, target_tcp, reference):
        """Exact position waypoint with orientation held to reference's endpoint."""
        with torch.no_grad():
            pose=self.physical(reference)
            tcp=self.path(reference)[...,-1,:]
            flange=pose[...,-1,:3] + torch.as_tensor(target_tcp,device=tcp.device,dtype=tcp.dtype)-tcp
            scale=torch.as_tensor(self.scale[:3],device=tcp.device,dtype=tcp.dtype)
            bias=torch.as_tensor(self.bias[:3],device=tcp.device,dtype=tcp.dtype)
            mask=torch.zeros(shape,device=tcp.device,dtype=torch.bool)
            values=torch.zeros(shape,device=tcp.device,dtype=tcp.dtype)
            i=self.horizon-1; mask[...,i,self.offset:self.offset+3]=True
            # Fix quaternion as well: otherwise TCP is not fixed by flange xyz.
            mask[...,i,self.offset+3:self.offset+7]=True
            values[...,i,self.offset:self.offset+3]=(flange-bias)/scale
            values[...,i,self.offset+3:self.offset+7]=reference[...,i,self.offset+3:self.offset+7]
            return mask,values
