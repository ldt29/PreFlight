"""DEV public-image edge point hypotheses inside a current parent mask.

GPU edge selection is task-agnostic and supplies no object or part identity.
Every point must be independently reviewed against the current image and pass
existing depth, association, planner and execution checks before any use.
"""
import hashlib
import numpy as np


def propose(frame,parent_mask,*,limit=24,spacing=12,patch_radius=1,image_margin=8):
    import torch
    import torch.nn.functional as F
    from pi05_depth_geometry import depth_target
    rgb=np.asarray(frame['rgb']);parent=np.asarray(parent_mask,bool)
    if rgb.dtype!=np.uint8 or rgb.shape[:2]!=parent.shape or parent.sum()<100:
        raise ValueError('current RGB and parent mask required')
    image=torch.as_tensor(rgb.copy(),device='cuda',dtype=torch.float32).permute(2,0,1)[None]/255.
    gray=(image*torch.tensor([.299,.587,.114],device='cuda')[None,:,None,None]).sum(dim=1,keepdim=True)
    k=torch.tensor([[-1.,0.,1.],[-2.,0.,2.],[-1.,0.,1.]],device='cuda')[None,None]
    gx=F.conv2d(gray,k,padding=1);gy=F.conv2d(gray,k.transpose(2,3),padding=1);score=(gx*gx+gy*gy).sqrt()
    score=F.avg_pool2d(score,kernel_size=3,stride=1,padding=1)[0,0].cpu().numpy()
    r=patch_radius;valid=parent.copy();margin=max(r,image_margin);valid[:margin,:]=False;valid[-margin:,:]=False;valid[:,:margin]=False;valid[:,-margin:]=False
    for dy in range(-r,r+1):
        for dx in range(-r,r+1):valid &= np.roll(np.roll(parent,dy,0),dx,1)
    score[~valid]=-1.;rows=[];reject=[]
    for _ in range(limit):
        index=int(np.argmax(score));y,x=np.unravel_index(index,score.shape);value=float(score[y,x])
        if value<=0:break
        score[max(0,y-spacing):y+spacing+1,max(0,x-spacing):x+spacing+1]=-1.
        mask=np.zeros_like(parent);mask[y-r:y+r+1,x-r:x+r+1]=True
        try:depth=depth_target(frame['depth_m'],[float(x),float(y)],frame['intrinsic'],np.linalg.inv(frame['world_from_optical']))
        except ValueError:reject.append('local_depth_unavailable');continue
        rows.append({'mask':mask,'pixel_xy':[int(x),int(y)],'raw_world_m':depth['world_xyz'],
          'mask_sha256':hashlib.sha256(mask.tobytes()).hexdigest(),'parent_mask_sha256':hashlib.sha256(parent.tobytes()).hexdigest(),
          'edge_score':value,'depth_measurement':depth,
          'scope':'public image point hypothesis only; parent instance and part identity unverified'})
    return rows,{'requested':limit,'generated':len(rows),'local_depth_rejections':reject,'spacing_pixels':spacing,
      'patch_radius_pixels':r,'image_margin_pixels':margin,'scope':'GPU image-edge points inside parent; no semantic or action authorization'}
