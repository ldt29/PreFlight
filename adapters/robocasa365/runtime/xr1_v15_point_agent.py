"""One RoboCasa WHICH/WHERE adapter to the existing tested G1 execution core.

No task branches or environment/scorer imports. SAM is lazy: lambda0 does not
load a segmenter or touch observations/planner/sampler/RNG. All versions remain
DEV until offline, checkpoint parity and matched A/A qualification completes.
"""
import hashlib
import json
import numpy as np
from PIL import Image, ImageDraw
from xr1_general_sensors import capture
from xr1_g1_point_tool import action_ref
from xr1_target_marks import SamProposals, mark_images, choice_prompt, parse_choice, packet_ref, FIELDS
from xr1_mask_geometry import MaskGeometry
from xr1_mark_crop_atlas import crop_atlases
from xr1_v14_point_agent import PointAgent, images


class WhichPointAgent(PointAgent):
    ledger_version='robocasa_v15_which_mask_actual_prefix_dev'

    def __init__(self,*args,proposer=None,segmentation_device='cpu',**kwargs):
        super().__init__(*args,**kwargs)
        self.proposer=proposer;self.segmentation_device=segmentation_device
        self.geometry=MaskGeometry(depth_profile='mask_foreground_v15_dev',consistency_profile='reprojection_occlusion_v15_dev')
        self.current_grounding=None;self.current_marks=None;self.current_choice=None

    def _review_target(self,sensor,obs,step,native,oid,prompt,visible):
        self.current_grounding=None;self.current_choice=None
        if self.proposer is None:self.proposer=SamProposals(device=self.segmentation_device)
        by={c['name']:self.proposer(c['rgb']) for c in sensor.cameras}
        # Fresh current parent selection; no saved labels/nominations/task-conditioned proposal generation.
        parent_pid=packet_ref(sensor,by)
        parent_views=mark_images(sensor,by)+crop_atlases(sensor,by)
        parent_question=choice_prompt(self.instruction,parent_pid,by)
        parent_question+=' Select a current object/functional-part parent mask using visible evidence. A later taskblind depth-surface tool may expose connected subsets; this does not establish identity or safety. Never assume a missing handle or occluded part.'
        parent_answer=self._ask(parent_question,parent_views,FIELDS,lambda x:parse_choice(x,parent_pid,by))
        parent_record={c:[{k:v for k,v in p.items() if k!='mask'} for p in ps] for c,ps in by.items()}
        with (self.directory/f'parent_review_{step:06d}.json').open('x') as f:json.dump({'packet_ref':parent_pid,'answer':parent_answer,'parents':parent_record},f,indent=2)
        if parent_answer['mode']=='select' and parent_answer['phase']=='approach':
            from surface_proposals import surfaces
            chosen={(m['camera'],m['mark']) for m in parent_answer['marks']}
            by={c['name']:surfaces(c,[p for p in by[c['name']] if (c['name'],p['mark']) in chosen]) for c in sensor.cameras}
        else:
            by={c['name']:[] for c in sensor.cameras}
        pid=packet_ref(sensor,by)
        views=mark_images(sensor,by)+crop_atlases(sensor,by)
        if self.candidate_visible:
            views += [(n,im) for n,im in images(sensor,{'native':native}) if n.endswith('_native_overlay')]
        question=choice_prompt(self.instruction,pid,by)
        question+=' These numbered regions are taskblind connected observed RGB-D subsets of a freshly nominated parent. Inspect actual functional part, not geometric eligibility. Reject wrong part, occluded or uncertain surfaces. Parent mask lineage is in the inventory; no prior identity approval is guaranteed.'
        question += " Crop atlases magnify the same numbered current RGB masks; inspect the inset and original view before claiming the selected mark is the named object or part."
        if self.candidate_visible:
            question+=' Red native paths are nominal projections only. Use only coarse object/phase evidence; output marks, never a direction or motion ranking.'
        if self.feedback_visible:
            question+=' Recent consumed-prefix public ledger, not object success: '+json.dumps(self.ledger.trust_view())
        answer=self._ask(question,views,FIELDS,lambda x:parse_choice(x,pid,by))
        self.current_marks=by;self.current_choice=answer
        folder=self.directory/'target_marks'/f'{step:06d}';folder.mkdir(parents=True,exist_ok=False)
        metadata={c:[{k:v for k,v in p.items() if k!='mask'} for p in ps] for c,ps in by.items()}
        with (folder/'choice.json').open('x') as f:
            json.dump({'observation_ref':oid,'mask_packet_ref':pid,'proposals':metadata,'choice':answer},f,indent=2,allow_nan=False)
        with (folder/'masks.npz').open('xb') as f:
            np.savez_compressed(f,**{c+'_'+str(p['mark']):p['mask'] for c,ps in by.items() for p in ps})
        decision={'observation_ref':oid,'candidate_ref':action_ref(native) if self.candidate_visible else None,
                  'mode':'no_edit','phase':answer['phase'],'phase_confidence':answer['confidence'],
                  'target_role':'interaction_target','object':answer['object'],'part':answer['part'],
                  'identity_status':answer['identity_status'],'confidence':answer['confidence'],
                  'keypoint':None,'surface_region':None,'reason_evidence':answer['observable_reason'],
                  'expected_effect':'Observe the public robot response; no object or task success claim.',
                  'expected_effect_scope':'ee_approach_only','recheck':'Reacquire current RGB-only masks at the next scheduled review.',
                  'veto_category':answer['veto_category'],'veto_evidence':None,
                  'design_version':'1.5','which_decision':answer,'mask_packet_ref':pid}
        if answer['mode']=='veto' or answer['phase']!='approach':
            self.geometry.clear();return decision
        grounded=self.geometry.ground(sensor,answer,by,pid)
        receipt=grounded['sources'][0];camera=receipt['camera']
        proposal=next(p for p in by[camera] if p['mark']==receipt['mark'])
        box=proposal['bbox']
        if not 4<=box[2]-box[0]<=96 or not 4<=box[3]-box[1]<=96:
            self.geometry.clear();raise ValueError('mask part exceeds unchanged range-region bounds')
        evidence={'observation_ref':oid,'mask_packet_ref':pid,'current_choice':answer,
                  'depth_support_profile':'mask_foreground_v15_dev','geometry':grounded,
                  'source_hashes':sensor.source_hashes}
        ref=hashlib.sha256(json.dumps(evidence,sort_keys=True,allow_nan=False).encode()).hexdigest()
        self.current_grounding=dict(grounded,target_ref=ref,confidence=answer['confidence'],evidence=evidence,
                                   target_mode='absolute',frame='base',phase='approach',
                                   target_source='current_selected_public_SAM_mask_RGBD_consensus')
        decision.update(mode='absolute_point',veto_category=None,
                        keypoint={'camera':camera,'pixel_xy':receipt['pixel_xy'],'image_size':[256,256],'point_role':'approach'},
                        surface_region={'camera':camera,'box_xyxy':box})
        return decision

    def _lift_target(self,obs,nomination,oid):
        if self.current_grounding is None or self.current_grounding['evidence']['observation_ref']!=oid:
            raise ValueError('no current mask geometry')
        return self.current_grounding

    def _verify_target(self,question,sensor,native,guided,world,oid,context,metadata):
        # Reallocate verification: model checks WHICH, host checks nominal G1
        # improvement and all execution/safety guards. No fine direction ranking.
        before=metadata.get('nominal_cost_before');after=metadata.get('nominal_cost_after')
        cost_ok=(type(before) in (int,float) and type(after) in (int,float)
                 and np.isfinite(before) and np.isfinite(after) and after<before)
        views=mark_images(sensor,self.current_marks)
        for camera in sensor.cameras:
            im=Image.fromarray(camera['rgb'].copy());draw=ImageDraw.Draw(im)
            p=np.linalg.solve(camera['world_from_camera'],np.r_[world,1.]);uv=camera['intrinsics']@p[:3]
            if p[2]>.02:
                uv=uv[:2]/uv[2]
                if np.isfinite(uv).all() and (uv>=0).all() and (uv<256).all():
                    x,y=map(float,uv);draw.line((x-4,y,x+4,y),fill='cyan',width=2);draw.line((x,y-4,x,y+4),fill='cyan',width=2)
            views.append((camera['name']+'_public_mask_point_identity',np.asarray(im)))
        if self.candidate_visible:
            views += [(n,im) for n,im in images(sensor,{'native':native,'guided':guided},world) if n.endswith('_overlay')]
        tr=context['target_ref']
        prompt=('RoboCasa v1.5 independent WHICH verification. Task: '+self.instruction+
                '\nCheck the selected object/PART and current noncontact approach phase using all views and the numbered masks. '
                'Cyan marks are host-computed public RGB-D points. Confirm only if current visible evidence supports the selected object/part scope. '
                'For noncontact approach an explicitly named object-body surface is valid and is not a grasp/contact keypoint. Reject a body/lid mask labelled as a handle/rim/control. '
                'Reject whole-object/part confusion, contradictory identity, contact/holding, or insufficient evidence. '
                'Do not rank nearby directions or output coordinates, offsets, distances or motion edits. '
                'The host separately checks finite bounded G1 cost improvement, native retention and stand-off; do not claim these as visual evidence. '
                'Return observation_ref,target_ref,identity_supported(boolean),reason_category(correct_object_part/wrong_object_or_part/wrong_phase/insufficient_visual_evidence),observable_reason. '
                'observation_ref='+oid+';target_ref='+tr+'. Selected WHICH: '+json.dumps(self.current_choice))
        fields=('observation_ref','target_ref','identity_supported','reason_category','observable_reason')
        def validate(answer):
            if not isinstance(answer,dict) or set(answer)!=set(fields) or answer['observation_ref']!=oid or answer['target_ref']!=tr:
                raise ValueError('WHICH verifier provenance/schema')
            if type(answer['identity_supported']) is not bool or answer['reason_category'] not in ('correct_object_part','wrong_object_or_part','wrong_phase','insufficient_visual_evidence'):
                raise ValueError('WHICH verifier category')
            if not isinstance(answer['observable_reason'],str) or not 5<=len(answer['observable_reason'])<=1200:
                raise ValueError('WHICH verifier observable evidence')
            return answer
        answer=self._ask(prompt,views,fields,validate)
        approved=cost_ok and answer['identity_supported'] and answer['reason_category']=='correct_object_part'
        return {'observation_id':oid,'native_ref':action_ref(native),'guided_ref':action_ref(guided),
                'choice':'guided' if approved else 'native',
                'reason_category':'better_approach_alignment' if approved else 'insufficient_visual_evidence',
                'observable_reason':answer['observable_reason'],
                'verifier_kind':'model_WHICH_identity_plus_host_G1_cost_not_fine_visual_ranking',
                'model_identity_review':answer,'host_nominal_cost_improved':cost_ok}

    def _admit_verifier(self,check,oid,native,guided):
        approved,_=super()._admit_verifier(check,oid,native,guided)
        return approved,('which_identity_and_host_G1_cost_approved' if approved else 'native_WHICH_or_cost_verifier_fallback')

    def _ledger_native(self,decision,record):
        result=super()._ledger_native(decision,record)
        which=decision.get('which_decision')
        if which is not None and which['mode']=='veto':
            # Existing source-linked waypoint-review ledger path accommodates
            # v1.5 observable veto taxonomy without falsely claiming invisibility.
            result['waypoint_review']={'status':'model_abstained','veto_structure_valid':True,
                                      'schema':'v1.5 strict numbered-mark boundary','which':which,
                                      'observation_ref':record['observation_ref'],
                                      'mask_packet_ref':decision['mask_packet_ref']}
        return result

    def metrics(self):
        result=super().metrics();result.update(active_profile='v1.5 WHICH marks / deterministic mask RGB-D / G1',
                                             depth_support_profile='mask_foreground_v15_dev',
                                             verification='model coarse identity + host G1 cost, not fine direction ranking')
        return result
