"""Generate bounded same-frame local hypotheses; never certifies object identity."""
import numpy as np
from xr1_single_view_depth import surface_from_depth

def propose(side,pixel_192,rgb,depth,clip,*,radius=4,max_color_distance=25.):
    uv=np.asarray(pixel_192,dtype=float);im=np.asarray(rgb);z=np.asarray(depth)
    if uv.shape!=(2,) or not np.isfinite(uv).all() or (uv<0).any() or (uv>=192).any() or im.shape!=(256,256,3) or im.dtype!=np.uint8 or z.squeeze().shape!=(256,256):raise ValueError('invalid_input')
    if radius!=4 or max_color_distance!=25.:raise ValueError('unregistered_parameters')
    x,y=map(int,np.rint(uv*256/192))
    if not 4<=x<252 or not 4<=y<252:raise ValueError('pixel_near_boundary')
    color=im[y,x].astype(float);candidates=[]
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            if not 0<dx*dx+dy*dy<=radius*radius:continue
            delta=float(np.linalg.norm(im[y+dy,x+dx].astype(float)-color))
            if delta>max_color_distance:continue
            p=[(x+dx)*192/256,(y+dy)*192/256]
            try:g=surface_from_depth(side,p,z,*clip)
            except ValueError:continue
            candidates.append((dx*dx+dy*dy,delta,dx,dy,p,g))
    if not candidates:return None
    # A clean patch on either side of a depth discontinuity is not enough
    # to identify which surface the model intended. Abstain on ambiguity.
    depths=[candidate[5]['depth_m'] for candidate in candidates]
    if max(depths)-min(depths)>.04:raise ValueError('local_reselection_ambiguous_surfaces')
    _,delta,dx,dy,p,g=min(candidates,key=lambda v:(v[0],v[1],v[2],v[3]))
    return {'pixel_192':p,'pixel_256':[x+dx,y+dy],'source_pixel_192':uv.tolist(),'offset_256':[dx,dy],'rgb_distance':delta,'geometry':g,'scope':'nearby same-color depth hypothesis only; not object identity or contact'}
