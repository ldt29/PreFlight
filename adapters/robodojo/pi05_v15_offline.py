"""Frozen saved-frame v1.5 assay. Public stages never load evaluator references."""
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np
from PIL import Image
from pi05_v15_marks import VIEWS,build,render,serializable,validate,PROMPT


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,value):p.open('x').write(json.dumps(value,indent=2,allow_nan=False))
def frames(folder):
    with np.load(folder/'capture.npz',allow_pickle=False) as z:
        return {v:{k:z[v+'__'+k].copy() for k in ('rgb','depth_m','intrinsic','world_from_optical')} for v in VIEWS}


def register(root,base):
    root.mkdir(exist_ok=False);public=root/'public';public.mkdir();private=root/'EVALUATOR_ONLY';private.mkdir();rows=[];refs=[]
    capture=base/'comparison_offline_v14_DEV_024b/captures'
    for repetition in range(3):
        for layout in range(16,26):
            case_id=f'{len(rows):03d}_layout{layout}_repeat{repetition}';folder=public/case_id;folder.mkdir()
            original=capture/str(layout)/'result';source=json.loads((original/'public.json').read_text());arrays={};sources=[]
            if repetition<2:
                name='rgbd_highprec_repeatA_DEV_030a' if repetition==0 else 'rgbd_highprec_repeatB_DEV_030b'
                runtime=base/name/'jobs'/str(layout)/'baseline/runtime_baseline';es=[json.loads(s) for s in (runtime/'events.jsonl').read_text().splitlines()]
                packet=next(e for e in es if e.get('event')=='rgbd_sensor_packet' and e['chunk']==0)
                p=Path(packet['archive_path']);sources.append({'path':str(p),'sha256':sha(p)})
                with np.load(p,allow_pickle=False) as z:arrays={k:z[k].copy() for k in z.files}
                candidate=np.asarray(packet['candidate_world_path_m'])
                fingerprint=json.loads((runtime/'initial_policy_fingerprint.json').read_text())
                if fingerprint['instruction_sha256']!=hashlib.sha256(source['instruction'].encode()).hexdigest():raise ValueError('task instruction source mismatch')
            else:
                for v in VIEWS:
                    p=original/(v+'.npz');sources.append({'path':str(p),'sha256':sha(p)})
                    with np.load(p,allow_pickle=False) as z:arrays.update({v+'__'+k:z[k].copy() for k in z.files})
                p=base/'comparison_offline_v14_DEV_024b/cases'/f'layout{layout}_anchor0/candidates.npz'
                with np.load(p,allow_pickle=False) as z:candidate=z['paths'][0].copy()
            with (folder/'capture.npz').open('xb') as stream:np.savez_compressed(stream,**arrays,candidate_world=candidate)
            write(folder/'case.json',{'case_id':case_id,'layout':layout,'repetition':repetition,'instruction':source['instruction'],
                'observation_ref':case_id+':native_saved_initial','capture_sha256':sha(folder/'capture.npz'),'source_refs':sources,
                'label_seed':111500+len(rows),'episode_scope':'independent initial capture; filter resets, no temporal-native qualification'})
            rows.append({'case_id':case_id,'folder':str(folder),'metadata_sha256':sha(folder/'case.json')})
            # References are separate and cannot enter public proposal/model stages.
            p=base/'rgbd_highprec_repeatA_DEV_030a/jobs'/str(layout)/'baseline/evaluator_private_baseline.json';body=json.loads(p.read_text())['state']['objects'];targets=json.loads((original/'EVALUATOR_ONLY_reference.json').read_text())['objects'];objects=[]
            for target in targets:
                name=target['identity'];variant=int(name.split('_rigid_block_')[1].split('_')[0]);asset=base.parents[1]/'RoboDojo/Assets/Object/RoboDojo/Rigid/block'/f'{variant:05d}'/'metadata.json'
                meta=json.loads(asset.read_text());objects.append(dict(target,pose=body[name]['pose'],bbox_extents_m=meta['geometry']['aligned_bbox']['extents'],metadata_ref={'path':str(asset),'sha256':sha(asset)}))
            ref=private/(case_id+'.json');write(ref,{'case_id':case_id,'objects':objects,'private_pose_source_sha256':sha(p),
                'reference':'Initial native CAD bounding-box occupancy proxy for object/upper-face support, plus independent native mesh top-face centroid for3Derror. No contact/grasp truth. Pose/camera/depth residuals reported.'})
            refs.append({'case_id':case_id,'reference':str(ref),'sha256':sha(ref)})
    write(root/'PUBLIC_MANIFEST.json',{'split':'DEV tuning v1.5 target-choice diagnostic','cases':rows,'n':30,'clusters':'10layouts,3distinct rendered initial captures each','semantic_scope':'Order-free stack-three-textured-blocks: any of three visible source blocks is a valid initial object. Upper-face support is separately scored.'})
    write(private/'MANIFEST.json',{'cases':refs})
    write(root/'PROTOCOL.json',{'design':'v1.5','split':'DEV tuning','assigned':30,'native_actions_added':0,'public_manifest_sha256':sha(root/'PUBLIC_MANIFEST.json'),
        'private_reference_manifest_sha256':sha(private/'MANIFEST.json'),'model':'gpt-6.1-terra','effort':'low','timeout_s':120,'retries':0,
        'proposals':'RGB-only class-agnostic SAM2.1 automatic32points/side,crop1/downscale2,IoU.8/stability.95; max12quality-ranked masks/view, area16..30%image; whole-mask and valid85–98percentile upper-support marks; randomized labels111500+caseindex',
        'geometry':'Nearest3x3interior to selected-mask centroid, native optical Z/K/extrinsics; current head+>=1wrist<=1cm; half-weight current/previous only after identity/frame/current-support checks. Independent initial cases reset filter.',
        'object_metric':'Selected support has>=80%finite mask pixels inside exactly one native CAD box+1mm and>=8supported pixels. Multiple valid source objects; report per-case valid-mark/total chance.',
        'part_metric':'Object-correct upper_surface_support mark with>=80%mask pixels within2mm of that CAD top plane; geometric visible upper-face proxy, not contact keypoint truth.',
        'point_reference':'Independent native mesh highest-horizontal-face centroid for the identified block; raw/filtered errors median,p90,max,<=1cm/2cm, invalid/NA retained. Wrong-object nearest-reference distance is secondary only.',
        'progression':'DEV-only task-relevant screen:object-correct>=24/30,part-correct>=21/30,end-to-end part+current-multiview+error<=1cm>=18/30,conditional geometric p90<=2cm. Otherwise fix proposals/geometry/choice before online. Not a universal tolerance or efficacy claim.',
        'legacy_comparator':'Exact old frozen Qwen3-VL-4B head-center prompt/normalized1000 parsing then native depth, same frames; component only, not full historical agent whose exact-frame decisions are unavailable.',
        'sealing':'Public proposals then mark replies then old component all content-sealed before scorer loads private refs; no target/GT seeds for SAM.',
        'uncertainty':'Report10-layout clustered accuracy; initial repeats are correlated. Raw/filtered initially identical; no claim that this tests temporal motion tracking.'})
    return rows


def segment(root):
    from pi05_v15_sam import Segmenter,encode
    model=Segmenter();manifest=json.loads((root/'PUBLIC_MANIFEST.json').read_text());completed=[]
    for i,row in enumerate(manifest['cases']):
        folder=Path(row['folder']);meta=json.loads((folder/'case.json').read_text());f=frames(folder);masks={};timing={};start=time.perf_counter()
        try:
            for view in VIEWS:
                masks[view],timing[view]=model(f[view]['rgb']);p=folder/(view+'_sam.npz');p.open('xb').write(encode(masks[view]))
            proposal=build(f,masks,observation_ref=meta['observation_ref'],label_seed=meta['label_seed'])
            with (folder/'proposal_masks.npz').open('xb') as stream:np.savez_compressed(stream,**{m['mark_id']:m['mask'] for m in proposal['marks']})
            write(folder/'proposal.json',serializable(proposal))
            with np.load(folder/'capture.npz',allow_pickle=False) as z:candidate=z['candidate_world'].copy()
            (folder/'marks.png').open('xb').write(render(f,proposal,candidate_world=candidate))
            result={'case_id':row['case_id'],'status':'ok','marks':len(proposal['marks']),'latency_s':time.perf_counter()-start,'views':timing,
                'proposal_sha256':sha(folder/'proposal.json'),'mask_archive_sha256':sha(folder/'proposal_masks.npz'),'panel_sha256':sha(folder/'marks.png')}
        except Exception as exc:result={'case_id':row['case_id'],'status':'error','error':type(exc).__name__+': '+str(exc),'latency_s':time.perf_counter()-start,'views':timing}
        write(folder/'SEGMENT_RESULT.json',result);completed.append(result);print(json.dumps({k:v for k,v in result.items() if k!='views'}),flush=True)
    write(root/'PROPOSALS_COMPLETE.json',{'cases':completed,'model_calls':0,'segmentation_view_invocations':sum(len(r['views']) for r in completed),'environment_actions':0})


def choose(root,codex):
    from cf_vendor.cf_v1 import backend
    from pi05_v14_backend import DirectCLI
    protocol=json.loads((root/'PROTOCOL.json').read_text());os.environ['MG_RUNTIME_MODEL']=protocol['model'];backend.PROMPT=PROMPT
    reviewer=DirectCLI(backend.TerraBackend(binary=codex,timeout=120));manifest=json.loads((root/'PUBLIC_MANIFEST.json').read_text());rows=[]
    for case in manifest['cases']:
        folder=Path(case['folder']);meta=json.loads((folder/'case.json').read_text());segment=json.loads((folder/'SEGMENT_RESULT.json').read_text())
        if segment['status']!='ok':result={'status':'not_called','output':None,'reason':'proposal_failure'};valid=False
        else:
            p=json.loads((folder/'proposal.json').read_text());request={'task':meta['instruction'],'proposal_set_ref':p['proposal_set_ref'],'observation_ref':p['observation_ref'],
                'marks':[{k:m[k] for k in ('mark_id','view','support_kind','mask_sha256')} for m in p['marks']],
                'candidate_information_available':True,'phase_evidence':'Initial public grippers open; candidate overlays are nominal only. No prior attempt/history.','sensor_convention':'All three native RGB-D views; depth display0..3metres opticalZ, invalid black.'}
            write(folder/'request.json',request);(folder/'prompt.txt').open('x').write(PROMPT)
            result=reviewer(request,(folder/'marks.png').read_bytes(),'low')
            try:validate(result.get('output'),p['proposal_set_ref'],p['marks']);valid=result['status']=='ok'
            except ValueError as exc:valid=False;result['schema_error']=str(exc)
        row={'case_id':case['case_id'],'valid_schema':valid,'result':result};write(folder/'CHOICE_RESULT.json',row);rows.append(row)
        print(json.dumps({'case_id':case['case_id'],'status':result['status'],'valid_schema':valid}),flush=True)
    write(root/'CHOICES_COMPLETE.json',{'cases':rows,'attempted_calls':sum(r['result']['status']!='not_called' for r in rows),'environment_actions':0,
        'seals':{r['case_id']:sha(Path(case['folder'])/'CHOICE_RESULT.json') for r,case in zip(rows,manifest['cases'])}})


def legacy(root,checkpoint):
    import torch
    from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
    from guide_grounding import parse_grounding
    from pi05_depth_geometry import depth_target
    model=Qwen3VLForConditionalGeneration.from_pretrained(checkpoint,dtype=torch.bfloat16,device_map='cuda:0',local_files_only=True).eval()
    processor=AutoProcessor.from_pretrained(checkpoint,local_files_only=True);manifest=json.loads((root/'PUBLIC_MANIFEST.json').read_text());rows=[]
    for case in manifest['cases']:
        folder=Path(case['folder']);meta=json.loads((folder/'case.json').read_text());f=frames(folder)['cam_head'];start=time.perf_counter()
        prompt=('List visible manipulable objects. Return only JSON with objects array; each entry has '
                'label, point_xy and boolean is_target. Coordinates are normalized integers 0 to 1000 '
                'across the image width and height; point at the object center. Mark exactly one target: '
                'the object to manipulate first to start the instruction. Use the stated sequence and '
                'object attributes. If the first object cannot be inferred, mark none. Task: '+meta['instruction'])
        try:
            image=Image.fromarray(f['rgb']).resize((320,240));messages=[{'role':'user','content':[{'type':'image','image':image},{'type':'text','text':prompt}]}]
            inputs=processor.apply_chat_template(messages,tokenize=True,padding=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda:0')
            with torch.inference_mode():tokens=model.generate(**inputs,max_new_tokens=768,do_sample=False)
            output=processor.batch_decode(tokens[:,inputs['input_ids'].shape[1]:],skip_special_tokens=True)[0];candidates=parse_grounding(output,f['rgb'].shape[1],f['rgb'].shape[0],normalized=True)
            targets=[c for c in candidates if c['is_target']];geometry=None;error=None
            if len(targets)==1:
                try:geometry=depth_target(f['depth_m'],targets[0]['point_xy'],f['intrinsic'],np.linalg.inv(f['world_from_optical']))
                except ValueError as exc:error=str(exc)
            result={'status':'ok','raw':output,'candidates':candidates,'geometry':geometry,'geometry_error':error,
                'tokens':{'input_tokens':int(inputs['input_ids'].shape[1]),'output_tokens':int(tokens.shape[1]-inputs['input_ids'].shape[1])}}
        except Exception as exc:result={'status':'error','error':type(exc).__name__+': '+str(exc)}
        result.update(case_id=case['case_id'],latency_s=time.perf_counter()-start);write(folder/'LEGACY_RESULT.json',result);rows.append(result);print(json.dumps({k:result[k] for k in ('case_id','status','latency_s')}),flush=True)
    write(root/'LEGACY_COMPLETE.json',{'cases':rows,'component_only':True,'calls':len(rows),'prompt_source':'terra_bell_grounding_split.py frozen head-center prompt; no candidate prior/roles/reviewer','seals':{r['case_id']:sha(Path(case['folder'])/'LEGACY_RESULT.json') for r,case in zip(rows,manifest['cases'])}})

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=('register','segment','choose','legacy'));p.add_argument('--root',type=Path,required=True);p.add_argument('--base',type=Path);p.add_argument('--codex');p.add_argument('--checkpoint');a=p.parse_args()
    if a.stage=='register':register(a.root,a.base)
    elif a.stage=='segment':segment(a.root)
    elif a.stage=='choose':choose(a.root,a.codex)
    else:legacy(a.root,a.checkpoint)
