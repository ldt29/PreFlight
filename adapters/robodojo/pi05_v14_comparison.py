"""Public K=4 presentation/schema and isolated native sampling for Dojo v1.4.

No environment access, private reference, reward or success. Comparison is
unqualified until its separately registered DEV offline gate passes.
"""
import io
import numpy as np
from PIL import Image, ImageDraw, ImageOps
from pi05_rgbd_packet import VIEWS, _project, array_ref, append_panels

PROMPT = '''Rank four unexecuted frozen-policy candidate command prefixes for the public task. Every candidate has one row with head/left-wrist/right-wrist projections (yellow left TCP, cyan right TCP); these are nominal FK commands, NOT predicted object motion. Native RGB-D and metric samples accompany all views. Use visible object/part identity, approach direction and phase; open fingers alone do not prove approach. Retreat/reset/contact/transport are not approach. Do not infer grasp, collision clearance or task success. Return ONLY JSON: ranking (all four display labels A,B,C,D exactly once, best first), all_equivalent (boolean), phase (approach/grasp/place/unknown), arm (left/right/none), confidence (0..1), reason_evidence (nonempty concrete visible comparison), target_part (visible part name or null). all_equivalent means no guidance, not permission to select another tool. Do not use private references or tools. Request: '''


def validate(reply):
    if not isinstance(reply, dict): raise ValueError('comparison object required')
    ranking=reply.get('ranking')
    if (not isinstance(ranking,list) or len(ranking)!=4 or sorted(ranking)!=list('ABCD') or
        type(reply.get('all_equivalent')) is not bool or
        reply.get('phase') not in ('approach','grasp','place','unknown') or
        reply.get('arm') not in ('left','right','none') or
        type(reply.get('confidence')) not in (float,int) or not np.isfinite(reply['confidence']) or
        not 0<=reply['confidence']<=1 or not isinstance(reply.get('reason_evidence'),str) or
        not reply['reason_evidence'].strip()): raise ValueError('invalid comparison schema')
    return reply


def native_four(candidate, *, enabled, sample, noise_for):
    # C0 is caller-owned. No extra RNG/model calls on the control-off entry.
    if not enabled: return [candidate], []
    samples=[candidate]; keys=[]
    for branch in (1,2,3):
        noise,ref=noise_for(branch)
        value=sample(noise)
        if hasattr(value,'block_until_ready'): value.block_until_ready()
        if np.asarray(value).shape!=np.asarray(candidate).shape or not np.isfinite(np.asarray(value)).all():
            raise ValueError('K4 candidate sampling failed')
        samples.append(value);keys.append(ref)
    return samples,keys


def rank_reference(paths, reply, mapping, arm):
    validate(reply)
    if reply['all_equivalent']: return None
    p=np.asarray(paths,float)
    if p.ndim!=4 or p.shape[0]!=4 or p.shape[2:]!=(2,3) or not np.isfinite(p).all():
        raise ValueError('four native decoded TCP paths required')
    if set(mapping)!=set('ABCD') or sorted(mapping.values())!=list(range(4)) or arm not in ('left','right'):
        raise ValueError('reversible display mapping/selected arm required')
    top=[mapping[x] for x in reply['ranking'][:2]]
    side=0 if arm=='left' else 1
    return (2*p[top[0],:,side]+p[top[1],:,side])/3


def panel(frames, refs, paths, *, label_seed):
    paths=np.asarray(paths,float)
    if paths.ndim!=4 or paths.shape[0]!=4 or paths.shape[2:]!=(2,3) or not np.isfinite(paths).all():
        raise ValueError('four calibrated all-arm paths required')
    order=np.random.default_rng(label_seed).permutation(4).tolist()
    mapping=dict(zip('ABCD',order)); width,height=960,4*268
    image=Image.new('RGB',(width,height),'black'); draw=ImageDraw.Draw(image)
    delivery=[]
    for row,(label,index) in enumerate(mapping.items()):
        for col,name in enumerate(VIEWS):
            frame=frames[name]; tile=Image.fromarray(frame['rgb']).copy(); od=ImageDraw.Draw(tile)
            uv,valid=_project(paths[index],frame)
            for side,color in enumerate(('yellow','cyan')):
                for i in range(1,len(uv)):
                    if valid[i-1:i+1,side].all() and np.max(np.abs(uv[i-1:i+1,side]))<1e6:
                        od.line([tuple(x) for x in uv[i-1:i+1,side]],fill=color,width=3)
                if valid[-1,side] and np.max(np.abs(uv[-1,side]))<1e6:
                    x,y=uv[-1,side];od.ellipse((x-5,y-5,x+5,y+5),outline=color,width=2)
            fitted=ImageOps.contain(tile,(320,240),Image.Resampling.NEAREST)
            x,y=col*320,row*268;image.paste(fitted,(x,y+28));draw.text((x+4,y+5),label+' '+name,fill='white')
            delivery.append({'display':label,'view':name,'panel_xy':[x,y+28],
                'native_size':list(tile.size),'display_size':list(fitted.size),'resize':'nearest aspect preserved'})
    stream=io.BytesIO();image.save(stream,format='PNG')
    png,sensors=append_panels(stream.getvalue(),frames,refs)
    return png,{'display_mapping':mapping,'candidate_refs':[array_ref(p) for p in paths],
        'delivery':delivery,'rgbd_sensor_packet':sensors,'prefix_length':paths.shape[1],
        'scope':'Nominal native FK commands; no predicted contact, grasp or object motion.'}
