"""v1.5 public SAM marks and deterministic native RGB-D geometry.

No object catalog, private reference, reward or model-authored coordinate is
accepted. Upper-surface support adapts target_v2.top_surface_point's85–98
height-percentile rule; it is a geometric proposal, not semantic part proof.
"""
import hashlib,io,json,random
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from pi05_rgbd_packet import VIEWS,_project,array_ref
from pi05_depth_geometry import depth_target
from pi05_v14_geometric_verify import surface_support

PROMPT='''You choose WHICH visible object/part to approach, and the observable task phase.
Choose only a numbered mark in the current proposal set. The host generates
all masks, pixel/3D points, actuator binding, strength and action timing. Never
output coordinates, boxes, offsets, directions, paths, strength or action indices.
Marks are class-agnostic SAM2 hypotheses. A whole-object silhouette does not
prove a requested part. Upper-surface support is a public-depth geometric
hypothesis; choose it only if the image shows the required object/part. Use all
views including wrists. Native paths are nominal commands, not future images.
Propose a supported target by default; veto only with an observable reason.
C0 heading toward the right object alone is not a reason to veto: do not judge
fine alignment. The host verifier decides the geometric value of guidance.
For approach select the source's visible functional surface. Grasp/place/contact,
withdrawal or unsupported parts require phase handoff, never invented geometry.
Return ONLY JSON: proposal_set_ref, phase (approach/grasp/transport/place/withdrawal/unknown),
selected_mark_id (string or null), target_object_or_part (specific visible description),
reason_evidence, veto (boolean), reason_category (null for a selection; otherwise
no_supported_mark/occluded_or_ambiguous/identity_contradiction/native_adequate/
phase_handoff/target_not_visible/grasp_evidence_missing), recheck (semantic text).
Do not read other files or use tools; answer from the supplied observations.'''
FIELDS={'proposal_set_ref','phase','selected_mark_id','target_object_or_part','reason_evidence','veto','reason_category'}
OPTIONAL={'recheck','expected_effect','confidence'}
CATEGORIES={'no_supported_mark','occluded_or_ambiguous','identity_contradiction','native_adequate','phase_handoff','target_not_visible','grasp_evidence_missing'}


def validate(reply,set_ref,marks):
    if not isinstance(reply,dict) or not FIELDS<=set(reply) or set(reply)-FIELDS-OPTIONAL:
        raise ValueError('semantic mark-only schema; executable geometry/extra fields forbidden')
    if reply['proposal_set_ref']!=set_ref:raise ValueError('stale proposal set')
    if reply['phase'] not in ('approach','grasp','transport','place','withdrawal','unknown') or type(reply['veto']) is not bool:
        raise ValueError('phase/veto schema')
    if not all(isinstance(reply[k],str) and reply[k].strip() for k in ('target_object_or_part','reason_evidence')):
        raise ValueError('observable semantic evidence required')
    mid=reply['selected_mark_id']
    if reply['veto']:
        if mid is not None or reply['reason_category'] not in CATEGORIES:raise ValueError('observable veto category required')
    elif type(mid) is not str or mid not in {m['mark_id'] for m in marks} or reply['reason_category'] is not None:
        raise ValueError('current supported mark required')
    return dict(reply)


def world_cloud(frame,mask):
    mask=np.asarray(mask,bool);z=frame['depth_m'];ys,xs=np.nonzero(mask&np.isfinite(z)&(z>0))
    rays=np.linalg.solve(frame['intrinsic'],np.stack([xs,ys,np.ones_like(xs)]));rays/=rays[2:3]
    camera=(rays*z[ys,xs]).T;t=frame['world_from_optical']
    return ys,xs,camera@t[:3,:3].T+t[:3,3]


def interior(mask):
    mask=np.asarray(mask,bool);inside=mask.copy()
    inside[[0,-1],:]=False;inside[:,[0,-1]]=False
    for dy in (-1,0,1):
        for dx in (-1,0,1):inside&=np.roll(np.roll(mask,dy,0),dx,1)
    ys,xs=np.nonzero(inside)
    if not len(xs):raise ValueError('no three-by-three supported interior')
    all_y,all_x=np.nonzero(mask);center=np.array([all_x.mean(),all_y.mean()])
    i=int(np.argmin((xs-center[0])**2+(ys-center[1])**2))
    return np.array([xs[i],ys[i]],float)


def upper_support(frame,mask):
    ys,xs,points=world_cloud(frame,mask)
    if len(points)<12:raise ValueError('insufficient current material')
    lo,hi=np.percentile(points[:,2],[85,98]);keep=(points[:,2]>=lo-.0001)&(points[:,2]<=hi+.0001)
    if keep.sum()<12 or np.ptp(points[keep,2])>.002:raise ValueError('no supported horizontal upper surface')
    result=np.zeros_like(mask,bool);result[ys[keep],xs[keep]]=True
    interior(result)
    return result


def build(frames,masks,*,observation_ref,label_seed):
    marks=[];rejected=[];inputs={}
    for view in VIEWS:
        frame=frames[view];inputs[view]={k:array_ref(v) for k,v in frame.items()}
        proposals=masks.get(view)
        if not isinstance(proposals,list):raise ValueError('all-view segmentation result required')
        eligible=[]
        for item in proposals:
            m=np.asarray(item['mask'],bool);score=float(item['score'])
            if m.shape!=frame['depth_m'].shape or not np.isfinite(score):raise ValueError('mask format')
            area=int(m.sum())
            if 16<=area<=.3*m.size and score>=.8:
                eligible.append((hashlib.sha256(m.tobytes()).hexdigest(),m,score))
        # Public quality then area/hash; no object labels, task or evaluator data.
        eligible=sorted(eligible,key=lambda x:(-x[2],int(x[1].sum()),x[0]))[:12]
        for digest,m,score in eligible:
            for kind in ('object_silhouette','upper_surface_support'):
                try:
                    support=m if kind=='object_silhouette' else upper_support(frame,m)
                    pixel=interior(support)
                    point=depth_target(frame['depth_m'],pixel,frame['intrinsic'],np.linalg.inv(frame['world_from_optical']))
                    marks.append({'view':view,'support_kind':kind,'mask':support.copy(),'parent_mask_sha256':digest,
                        'mask_sha256':hashlib.sha256(support.tobytes()).hexdigest(),'mask_score':score,
                        'area':int(support.sum()),'pixel_xy':pixel.tolist(),'raw_world_m':point['world_xyz'],
                        'depth_measurement':point,'point_rule':'nearest3x3interior_to_mask_centroid',
                        'part_rule':'whole SAM mask' if kind=='object_silhouette' else 'public world-height85–98percentile ±0.1mm, spread<=2mm; geometric upper support only'})
                except ValueError as exc:rejected.append({'view':view,'parent_mask_sha256':digest,'kind':kind,'reason':str(exc)})
    labels=list(range(1,len(marks)+1));random.Random(label_seed).shuffle(labels)
    for m,label in zip(marks,labels):m['mark_id']=str(label)
    public=[{k:v for k,v in m.items() if k not in ('mask','pixel_xy','raw_world_m','depth_measurement')} for m in marks]
    content={'observation_ref':observation_ref,'input_refs':inputs,'label_seed':label_seed,'marks':public}
    ref=hashlib.sha256(json.dumps(content,sort_keys=True,allow_nan=False).encode()).hexdigest()
    return {'proposal_set_ref':ref,'observation_ref':observation_ref,'marks':marks,'rejected':rejected,'inputs':inputs,'label_seed':label_seed}


def project_point(frame,p):
    q=np.linalg.solve(frame['world_from_optical'],np.r_[p,1.])
    if q[2]<=0:raise ValueError('point behind camera')
    u=frame['intrinsic']@q[:3];return u[:2]/u[2]


def current_support(frames,mark,p):
    frame=frames[mark['view']];pixel=project_point(frame,p);x,y=np.rint(pixel).astype(int)
    if not (1<=x<mark['mask'].shape[1]-1 and 1<=y<mark['mask'].shape[0]-1) or not mark['mask'][y-1:y+2,x-1:x+2].all():
        raise ValueError('filtered point off current support mask')
    point=depth_target(frame['depth_m'],pixel,frame['intrinsic'],np.linalg.inv(frame['world_from_optical']))
    if np.linalg.norm(np.asarray(point['world_xyz'])-p)>.01:raise ValueError('current source depth contradiction')
    support=surface_support(frames,p)
    if not support[0]['supported'] or sum(s['supported'] for s in support)<2:raise ValueError('head plus wrist surface support unavailable')
    return support


class CurrentFilter:
    def __init__(self):self.last=None
    def missing(self):self.last=None
    def update(self,frames,mark,*,semantic_identity,frame_ref,observation_ref):
        raw=np.asarray(mark['raw_world_m'],float);raw_support=current_support(frames,mark,raw)
        selected=raw.copy();association='new_current_measurement';previous=self.last
        if previous and previous['identity']==semantic_identity and previous['frame_ref']==frame_ref:
            if previous['observation_ref']==observation_ref:raise ValueError('duplicate review cannot reacquire')
            if np.linalg.norm(previous['point']-raw)<=.01:
                tentative=.5*raw+.5*previous['point']
                try:current_support(frames,mark,tentative);selected=tentative;association='current_supported_half_weight_filter'
                except ValueError:association='filter_reset_current_support'
            else:association='filter_reset_current_geometric_jump'
        support=current_support(frames,mark,selected)
        self.last={'identity':semantic_identity,'frame_ref':frame_ref,'observation_ref':observation_ref,'point':selected.copy()}
        return selected,{'raw_world_m':raw.tolist(),'filtered_world_m':selected.tolist(),'association':association,
            'weights_current_previous':[.5,.5] if association=='current_supported_half_weight_filter' else [1.,0.],
            'raw_multiview':raw_support,'filtered_multiview':support,'current_mask_sha256':mark['mask_sha256'],
            'scope':'Current measurement required; semantic identity association is a hypothesis, not private identity truth.'}


def render(frames,proposal,*,candidate_world=None):
    font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
    marks=proposal['marks'];width=1440;tile=(480,360);rows=(len(marks)+14)//15
    image=Image.new('RGB',(width,1152+rows*112),'black');draw=ImageDraw.Draw(image)
    for col,view in enumerate(VIEWS):
        frame=frames[view];raw=Image.fromarray(frame['rgb']);marked=raw.copy();md=ImageDraw.Draw(marked)
        if candidate_world is not None:
            uv,valid=_project(candidate_world,frame)
            for side,color in enumerate(('yellow','cyan')):
                for i in range(1,len(uv)):
                    if valid[i-1:i+1,side].all() and np.max(np.abs(uv[i-1:i+1,side]))<1e6:md.line([tuple(p) for p in uv[i-1:i+1,side]],fill=color,width=3)
        for mark in (m for m in marks if m['view']==view):
            x,y=mark['pixel_xy'];color='magenta' if mark['support_kind'] in ('upper_surface_support','current_parent_local_point') else 'lime'
            md.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2);md.text((x+5,y-10),mark['mark_id'],fill=color,font=font,stroke_width=1,stroke_fill='black')
        depth=frame['depth_m'];valid=np.isfinite(depth)&(depth>0);gray=np.where(valid,np.clip(depth/3,0,1)*255,0).astype(np.uint8)
        for row,panel in enumerate((raw,marked,Image.fromarray(gray).convert('RGB'))):
            image.paste(panel.resize(tile,Image.Resampling.NEAREST),(col*480,row*384+24));draw.text((col*480+4,row*384+2),view+(' raw RGB',' marks/C0',' native Z,0–3m')[row],font=font,fill='white')
    for i,mark in enumerate(sorted(marks,key=lambda m:int(m['mark_id']))):
        frame=frames[mark['view']];ys,xs=np.nonzero(mark['mask']);box=(max(0,int(xs.min())-4),max(0,int(ys.min())-4),min(frame['rgb'].shape[1],int(xs.max())+5),min(frame['rgb'].shape[0],int(ys.max())+5))
        crop=Image.fromarray(frame['rgb']).crop(box);crop.thumbnail((92,80))
        x=(i%15)*96;y=1152+(i//15)*112;image.paste(crop,(x,y+30));draw.text((x+2,y),mark['mark_id']+(' upper' if mark['support_kind']=='upper_surface_support' else ' local' if mark['support_kind']=='current_parent_local_point' else ' obj'),font=font,fill='white')
    data=io.BytesIO();image.save(data,format='PNG');return data.getvalue()


def serializable(proposal):
    return dict(proposal,marks=[{k:v for k,v in m.items() if k!='mask'} for m in proposal['marks']])


def append_history(png,old):
    with Image.open(io.BytesIO(png)) as source:image=source.convert('RGB')
    result=Image.new('RGB',(image.width,image.height+384),'black');result.paste(image,(0,0));draw=ImageDraw.Draw(result)
    for i,view in enumerate(VIEWS):
        result.paste(Image.fromarray(old[view]).resize((480,360),Image.Resampling.NEAREST),(i*480,image.height+24))
        draw.text((i*480+4,image.height+4),'Earlier policy observation '+view+' (no current marks)',fill='white')
    data=io.BytesIO();result.save(data,format='PNG');return data.getvalue()
