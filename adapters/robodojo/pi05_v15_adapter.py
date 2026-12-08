"""Thin Dojo v1.5 WHICH→public mask WHERE→qualified G1 HOW adapter."""
import copy,hashlib,io,json,os,time
import numpy as np
from PIL import Image,ImageDraw
from pi05_live_adapter import MemGuideModel
from pi05_v15_marks import build,render,serializable,validate,CurrentFilter,project_point,PROMPT,VIEWS,append_history
from pi05_v15_sam import request as sam_request,encode
from pi05_v15_host import bind_arm
from pi05_identity_recheck import marked,check_identity
from pi05_control_inputs import review_inputs
from cf_vendor.cf_v1 import backend


class V15Model(MemGuideModel):
    def __init__(self,model_cfg):
        if os.environ.get('MG_AGENT_V15')!='1':raise ValueError('registered v1.5 entry required')
        super().__init__(model_cfg)
        if not (self.v14_enabled and self.point_enabled and self.rgbd_enabled and self.approach_only and self.execution_enabled) or self.comparison_enabled:
            raise ValueError('v1.5 requires qualified absolute G1/native RGB-D/guard profile; comparison not default')
        self.v15_filter=CurrentFilter();self.v15_review_serial=0;self.v15_track=None
        flag=os.environ.get('MG_V15_GEOMETRY_PRIOR','0')
        if flag not in ('0','1'):raise ValueError('invalid registered v1.5 geometry-prior flag')
        self.v15_geometry_prior_enabled=flag=='1'
        tool_flag=os.environ.get('MG_V15_TOOL_USE','0')
        if tool_flag not in ('0','1'):raise ValueError('invalid registered tool-use flag')
        self.v15_tool_use_enabled=tool_flag=='1'
        self._log({'event':'v15_init','design_version':'1.5','proposal_source':'publicRGB_only_SAM2automatic',
            'raw_agent_role':'current mark/phase/observable veto only','geometry':'SAM support centroid→native depth/calibration→multiview→current-associated filter',
            'HOW':'unchanged qualified G1 decoder/cap/schedule/precision/guards','no_privileged_runtime_inputs':True,
            'public_native_geometry_prior':self.v15_geometry_prior_enabled,
            'tool_use_v1':self.v15_tool_use_enabled})

    def reset(self):
        super().reset()
        self.v15_filter=CurrentFilter();self.v15_review_serial=0;self.v15_track=None

    def _contract_record(self,report):
        report['design_version']='1.5'
        return super()._contract_record(report)

    def _decide(self,raw,cal,state,observation,noise,rng,candidate,physical,previous_head,previous_wrists):
        native=physical[:self.horizon].copy()
        if self.mode=='baseline':return native,{'design_version':'1.5','admission':'baseline','target_mode_applied':'no_edit','native_sampler_mode':'native_C0'}
        report={'design_version':'1.5','target_source':'agent_mark_SAM_native_RGBD',
            'grasp_confirmed':bool(self.grasp_gate.confirmed),'holding_scope':'No grasp/place authorization; open public grippers plus existing static assumed-empty planner are not proof of empty hands.'}
        def handoff(reason,*,clear_measurement=True,**fields):
            if clear_measurement:self.v15_filter.missing()
            return native.copy(),dict(report,admission=reason,**fields)
        if self.grasp_gate.confirmed or np.min(state[[6,13]])<.9:
            return handoff('v15_grasp_or_closed_gripper_native_handoff')
        budget=self.v14_budget
        confirm_pending=bool(getattr(self,'v15_track',None) and self.v14_latch.hold and not self.v14_latch.active)
        minimum_tools=6 if confirm_pending else (6 if getattr(self,'v15_tool_use_enabled',False) else 5)
        report['track_schedule']={'branch':'pending_confirmation' if confirm_pending else 'ordinary_review','minimum_host_tools':minimum_tools,'model_calls_reserved':1 if confirm_pending else None,'available_model_credit':budget.available()}
        if not budget.available() or budget.tools+minimum_tools>min(64,8+8*(budget.commands//64)):
            return handoff('v15_paced_review_not_due',clear_measurement=False)
        review_started=time.monotonic()
        frames,refs,paths,candidate_ref=self._current_rgbd();masks={};perception=[]
        for view in VIEWS:
            timeout=budget.tool('v15_SAM_'+view);start=time.perf_counter()
            if getattr(self,'v15_tool_use_enabled',False):
                remaining=90-(start-review_started)-20
                if remaining<=0:return handoff('v15_tool_perception_final_reserve_unavailable')
                timeout=min(timeout,10.,remaining)
            try:rows,meta=sam_request(frames[view]['rgb'],os.environ['MG_V15_SAM_URL'],timeout)
            except Exception as exc:
                self._log({'event':'v15_perception_call','chunk':self.chunk,'view':view,'status':'error','elapsed_s':time.perf_counter()-start,'error':type(exc).__name__+': '+str(exc)[:160]})
                return handoff('v15_segmentation_unavailable',error=type(exc).__name__+': '+str(exc)[:160])
            if meta.get('input_rgb_sha256')!=hashlib.sha256(np.ascontiguousarray(frames[view]['rgb']).tobytes()).hexdigest():
                return handoff('v15_segmentation_source_mismatch')
            p=self.out/f'v15_sam_{self.chunk:04d}_{view}.npz';p.open('xb').write(encode(rows));masks[view]=rows
            row={'view':view,'source_observation_ref':refs['observation_ref'],'source_rgb_sha256':hashlib.sha256(np.ascontiguousarray(frames[view]['rgb']).tobytes()).hexdigest(),'status':'ok','elapsed_s':time.perf_counter()-start,'metadata':meta,'archive':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
            perception.append(row);self._log(dict(row,event='v15_perception_call',chunk=self.chunk))
        proposal=build(frames,masks,observation_ref=refs['observation_ref'],label_seed=111500+self.v15_review_serial);self.v15_review_serial+=1
        if confirm_pending:
            from pi05_track_local_candidates import augment
            budget.tool('agent_inspect_local_points')
            try:
                proposal,local_receipt=augment(frames,proposal,self.v15_track['point_world_m'])
            except (ValueError,RuntimeError) as exc:
                local_receipt={'status':'unavailable','reason':type(exc).__name__+': '+str(exc)[:160], 'observation_ref':refs['observation_ref']}
            report['track_local_candidates']=local_receipt
            local_path=self.out/f'v15_confirmation_local_points_{self.chunk:04d}.json'
            local_path.open('x').write(json.dumps(local_receipt,indent=2,allow_nan=False))
        p=self.out/f'v15_proposal_{self.chunk:04d}.json';p.open('x').write(json.dumps(serializable(proposal),indent=2,allow_nan=False))
        mp=self.out/f'v15_masks_{self.chunk:04d}.npz'
        with mp.open('xb') as stream:np.savez_compressed(stream,**{m['mark_id']:m['mask'] for m in proposal['marks']})
        visible=self.mode!='observation_guidance';png=render(frames,proposal,candidate_world=paths if visible else None)
        # Raw observation history is allowed in every nonbaseline arm. It is
        # not an intervention receipt, and has no old numbered target marks.
        history_ref=None
        if previous_head is not None and all(k in previous_wrists for k in ('left','right')):
            old={'cam_head':previous_head,'cam_left_wrist':previous_wrists['left'],'cam_right_wrist':previous_wrists['right']}
            history=self.out/f'v15_history_{self.chunk:04d}.npz'
            with history.open('xb') as stream:np.savez_compressed(stream,**old)
            history_ref={'path':str(history),'sha256':hashlib.sha256(history.read_bytes()).hexdigest()}
            png=append_history(png,old)
        panel=self.out/f'v15_panel_{self.chunk:04d}.png';panel.open('xb').write(png)
        source={'proposal_set_ref':proposal['proposal_set_ref'],'proposal_ref':{'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()},
            'mask_archive_ref':{'path':str(mp),'sha256':hashlib.sha256(mp.read_bytes()).hexdigest()},
            'panel_ref':{'path':str(panel),'sha256':hashlib.sha256(png).hexdigest()},'history_ref':history_ref,
            'sensor_observation_ref':refs['observation_ref'],'source_sensor_archive_sha256':refs['archive_sha256'],
            'candidate_ref':candidate_ref if visible else None,'perception':perception}
        report['v15_proposal']=source
        request={'design_version':'1.5','v15_call_kind':'which','task':raw['instruction'],
            'proposal_set_ref':proposal['proposal_set_ref'],'observation_ref':refs['observation_ref'],
            'marks':[{k:m[k] for k in ('mark_id','view','support_kind','mask_sha256')} for m in proposal['marks']],
            'proposal_refs':source,'candidate_information_available':visible,'intervention_feedback_available':self.mode=='agent',
            'phase_evidence':'Current public grippers are open; any appended earlier RGB is observation history, not holding/task-success truth.',
            'sensor_convention':'All3nativeRGBDviews; depth opticalZ, displayed0..3metres, invalidblack.',
            'intervention_ledger':self.ledger.feedback() if self.mode=='agent' else None}
        request=review_inputs(request,self.mode)
        semantic_prompt=PROMPT
        if getattr(self,'v15_geometry_prior_enabled',False):
            from pi05_v15_geometry_prior import decorate,PROMPT as semantic_prompt
            request,context=decorate(request,frames,proposal,paths)
            p=self.out/f'v15_geometry_prior_{self.chunk:04d}.json'
            p.open('x').write(json.dumps(context,indent=2,allow_nan=False))
            report['v15_geometry_prior']={'path':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),
                'candidate_information_available':visible,'source_observation_ref':refs['observation_ref']}
        confirmation=None
        if confirm_pending:
            from pi05_track_confirmation import confirm
            semantic,confirmation=confirm(self.agent,backend,request,png,self.v15_track['image'],proposal['marks'],review_started)
            report['track_confirmation']=confirmation
            if semantic is None:return handoff('v15_confirmation_unavailable')
            reply={'status':'ok','output':semantic,'tokens':confirmation['usage'],'track_confirmation':confirmation}
        elif getattr(self,'v15_tool_use_enabled',False):
            from pi05_v15_tool_live import choose
            reply=choose(self,request,png,frames,proposal,paths,cal,state,review_started)
            derived=reply.pop('_dev_proposal')
            if derived['proposal_set_ref'] != proposal['proposal_set_ref']:
                proposal=derived
                dp=self.out/f'v15_local_proposal_{self.chunk:04d}.json'
                dp.open('x').write(json.dumps(serializable(proposal),indent=2,allow_nan=False))
                dm=self.out/f'v15_local_masks_{self.chunk:04d}.npz'
                with dm.open('xb') as stream:np.savez_compressed(stream,**{m['mark_id']:m['mask'] for m in proposal['marks']})
                report['v15_local_proposal']={'proposal_set_ref':proposal['proposal_set_ref'],'proposal_sha256':hashlib.sha256(dp.read_bytes()).hexdigest(),'masks_sha256':hashlib.sha256(dm.read_bytes()).hexdigest(),'path':str(dp),'masks_path':str(dm)}
            report['tool_use_v1']=reply['tool_use_v1']
        else:
            old_prompt=backend.PROMPT
            try:backend.PROMPT=semantic_prompt;reply=self.agent(request,png,'low')
            finally:backend.PROMPT=old_prompt
        report['v15_semantics']={'raw_reply':copy.deepcopy(reply),'proposal_set_ref':proposal['proposal_set_ref'],'schema':'current numbered semantic marks only'}
        if reply.get('status')!='ok':return handoff('review_error')
        if getattr(self,'v15_tool_use_enabled',False) and not reply['output']['veto'] and reply['output']['phase']!='approach':
            report['v15_canonical_semantic_scope']={'kind':'host_handoff','category':'observable_phase'}
            return handoff('v15_observable_phase_native_handoff',semantic_phase=reply['output']['phase'])
        try:d=validate(reply.get('output'),proposal['proposal_set_ref'],proposal['marks'])
        except ValueError as exc:return handoff('v15_semantic_schema_invalid',error=str(exc))
        report['v15_semantics']['validated']=d
        from pi05_v15_scope import canonical
        semantic_scope=canonical(d);report['v15_canonical_semantic_scope']=semantic_scope
        if d['veto']:return handoff('agent_veto' if semantic_scope['kind']=='agent_veto' else 'v15_'+semantic_scope['category'],decision={'status':'ok','output':{'phase':d['phase'],'reason':d['reason_evidence'],'intervene':False,'arm':'none','strength':0}})
        if d['phase']!='approach':return handoff('v15_observable_phase_native_handoff',decision={'status':'ok','output':{'phase':d['phase'],'reason':d['reason_evidence'],'intervene':False,'arm':'none','strength':0}})
        mark=next(m for m in proposal['marks'] if m['mark_id']==d['selected_mark_id']);report['v15_selected_mark']={k:v for k,v in mark.items() if k!='mask'}
        role=d['target_object_or_part'];before_gate=copy.deepcopy(self.target_gate)
        observed_hash=hashlib.sha256(np.asarray(raw['vision']['cam_head']['color']).tobytes()).hexdigest()
        reobserve=self.target_gate.check(role,mark['raw_world_m'],observed_hash,self.chunk);report['target_reobserve']=reobserve
        if not reobserve['accepted']:return handoff('target_displacement_unconfirmed')
        head_xy=project_point(frames['cam_head'],mark['raw_world_m']);current_identity=marked(Image.fromarray(frames['cam_head']['rgb']),head_xy)
        if reobserve['reason'] in ('reobserved_consistent_jump','three_frame_consistent_motion'):
            identity_agent=self.agent
            if getattr(self,'v15_tool_use_enabled',False):
                from pi05_v15_tool_live import identity_guard
                try:identity_agent=identity_guard(self,reply,review_started)
                except ValueError:
                    self.target_gate=before_gate;return handoff('v15_required_identity_review_budget_unavailable')
            identity=check_identity(identity_agent,backend,self.identity_reference if self.identity_role==role else None,current_identity,role,self.out/f'v15_identity_{self.chunk:04d}.png',prior_wrists=self.focus_wrists,current_wrists={k:frames['cam_'+k+'_wrist']['rgb'] for k in ('left','right')})
            report['target_identity_recheck']=identity
            if identity.get('same_object') is not True:
                self.target_gate=before_gate;return handoff('target_identity_unconfirmed')
        try:point,geometry=self.v15_filter.update(frames,mark,semantic_identity=role,frame_ref=self._execution_frame(cal),observation_ref=refs['observation_ref'])
        except ValueError as exc:return handoff('v15_current_geometry_unavailable',error=str(exc))
        report['v15_geometry']=geometry;self.identity_reference=current_identity;self.identity_role=role;self.object_role=role
        self.focus_wrists={k:frames['cam_'+k+'_wrist']['rgb'].copy() for k in ('left','right')}
        current=self._native_tcp_paths(state[None,:],cal)[0];arm,binding=bind_arm(state,current,paths,point);report['v15_actuator_binding']=binding
        if arm is None:
            from pi05_candidate_feasibility_dev import stalled_arm
            arm, stalled=stalled_arm(state,current,point,phase=d['phase'],identity_current=True,receipt_current=bool((getattr(self,'v15_tool_use_enabled',False) and reply.get('tool_use_v1',{}).get('status')=='ok') or (confirmation and confirmation['status']=='ok' and confirmation['same_object'] is True and confirmation['same_part'] is True)),native_paths=paths)
            report['candidate_feasibility']=stalled
            if arm is None:return handoff('v15_native_approach_binding_unavailable')
        # Prior latch credit may only survive a fresh semantic, geometric and
        # pairwise visual identity check for the same functional part and arm.
        previous=self.v15_track
        track={'observation_ref':refs['observation_ref'],'role':role,'arm':arm,
               'point_world_m':np.asarray(point).tolist(),'phase':'approach','head_rgb_sha256':observed_hash}
        if self.v14_latch.hold and previous:
            from pi05_track_phase import continuity
            same,reason=continuity(previous,track)
            report['track_continuity']={'geometry_and_labels':reason}
            if reason=='duplicate_observation':
                return handoff('v15_duplicate_track_observation')
            if same and confirmation is not None:
                same=confirmation['status']=='ok' and confirmation['same_object'] is True and confirmation['same_part'] is True
                report['track_identity_review']=confirmation
            elif same:
                try:
                    if 'target_identity_recheck' in report:
                        raise ValueError('identity review budget already consumed')
                    identity_agent=self.agent
                    if getattr(self,'v15_tool_use_enabled',False):
                        from pi05_v15_tool_live import identity_guard
                        identity_agent=identity_guard(self,reply,review_started)
                    pair=check_identity(identity_agent,backend,previous['image'],current_identity,role,
                        self.out/f'v15_track_identity_{self.chunk:04d}.png',prior_wrists=previous['wrists'],
                        current_wrists={k:frames['cam_'+k+'_wrist']['rgb'] for k in ('left','right')}, require_same_part=True)
                    same=pair.get('status') == 'ok' and pair.get('same_object') is True and pair.get('same_part') is True
                    report['track_identity_review']=pair
                except (ValueError,KeyError, OSError) as exc:
                    same=False
                    report['track_identity_review']={'status':'unavailable','reason':str(exc)}
            if not same:
                report['track_reset']=self.v14_latch.clear('track_identity_part_arm_or_observation_unconfirmed')
        elif self.v14_latch.hold:
            report['track_reset']=self.v14_latch.clear('track_reference_unavailable')
        track['track_id']=(previous['track_id'] if previous and self.v14_latch.hold else
                           hashlib.sha256((refs['observation_ref']+'/'+role+'/'+arm).encode()).hexdigest()[:16])
        report['temporal_track']=dict(track, evidence='fresh semantic mark, native multiview geometry and arm binding; pairwise identity required for retained credit')
        self.v15_track=dict(track,image=current_identity,wrists={k:frames['cam_'+k+'_wrist']['rgb'].copy() for k in ('left','right')})
        host={'target_visible':True,'target_point_on_target':True,'intervene':True,'target_part':role,'arm':arm,'strength':1,'phase':'approach',
            'reason':d['reason_evidence'],'uncertainty':'Mark identity/part are semantic hypotheses; host native geometry is not grasp/contact proof.',
            'expected_effect':'Host G1 reduces selected native endpoint distance to current mask functional point; object outcome unknown.','recheck':d.get('recheck','Fresh marked masks and native RGB-D next paced review.'),'veto_category':None,'veto_evidence':None}
        report.update(target_role=(previous['role'] if previous and self.v14_latch.hold and previous['track_id']==track['track_id'] else role),grasp_confirmed=bool(self.grasp_gate.confirmed),target_part_hypothesis=role)
        from pi05_point_tool import execute
        return execute(self,raw=raw,cal=cal,state=state,observation=observation,noise=noise,rng=rng,candidate=candidate,physical=physical,
            decision=host,keypoint_world_m=point,pixel_xy=project_point(frames['cam_head'],point),evidence=report,
            review={'status':'ok','output':host,'raw_semantic_reply':reply,'host_adaptation':'Only mark/phase came from model. Point,arm,strength andwindow are host-produced.'})

