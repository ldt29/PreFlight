"""Public-only RoboCasa v1.4 point fallback after comparison qualification fails.

No environment, object poses, benchmark scorer, rewards or task branches.
The caller supplies one native chunk, a same-history sampler callback and later
actual action receipts. Existing frame/identity/grasp/range guards stay in force.
"""
from dataclasses import dataclass
import hashlib
import json
import time
import numpy as np
from PIL import Image, ImageDraw
from core import CAMERAS, STATE_KEYS
from planner import BudgetExhausted, TokenBudgetExhausted, PlannerInfrastructureFailure
from xr1_contract_ledger import ContractLedger
from xr1_general_sensors import capture
from xr1_g1_point_tool import action_ref
from xr1_relative_phase import RelativeApproachOnly, region_points
from xr1_relative_execution_guard import RelativeExecutionGuard
from xr1_review_budget import review_budget
from xr1_rgbd_keypoint import lift
from xr1_structured_evidence import validate as validate_evidence, prompt as evidence_prompt
from xr1_v14_comparison import nominal, verify, StageHysteresis, REASONS
from xr1_v14_guidance import PROFILE
from xr1_view_quality import inspect_views

FIELDS = ('observation_ref','candidate_ref','mode','phase','phase_confidence',
          'target_role','object','part','identity_status','confidence','keypoint',
          'surface_region','reason_evidence','expected_effect','expected_effect_scope',
          'recheck','veto_category','veto_evidence')


def images(sensor, plans, target_world=None):
    """All original RGB views, native depth maps and source-camera projections."""
    result=[]
    for camera in sensor.cameras:
        name=camera['name'];result.append((name+'_unmarked_identity_RGB',camera['rgb']))
        inverse=np.linalg.inv(camera['world_from_camera']);K=camera['intrinsics']
        for label,action in plans.items():
            path=nominal(action,sensor.ee_base)
            world=path@sensor.world_from_base[:3,:3].T+sensor.world_from_base[:3,3]
            camera_path=world@inverse[:3,:3].T+inverse[:3,3]
            image=Image.fromarray(camera['rgb'].copy());draw=ImageDraw.Draw(image)
            previous=None;visible=0
            for i,p in enumerate(camera_path):
                uv=K@p
                if p[2]>.02:
                    uv=uv[:2]/uv[2]
                    if np.isfinite(uv).all() and (uv>=0).all() and (uv<256).all():
                        x,y=map(float,uv)
                        if previous is not None:draw.line((*previous,x,y),fill='red',width=2)
                        if i in (3,7,11,15):draw.ellipse((x-2,y-2,x+2,y+2),fill='red',outline='white')
                        previous=(x,y);visible+=1;continue
                previous=None
            if target_world is not None:
                p=inverse@np.r_[target_world,1.];uv=K@p[:3]
                if p[2]>.02:
                    uv=uv[:2]/uv[2]
                    if (uv>=0).all() and (uv<256).all():
                        x,y=map(float,uv);draw.line((x-4,y,x+4,y),fill='cyan',width=2);draw.line((x,y-4,x,y+4),fill='cyan',width=2)
            draw.rectangle((0,0,255,16),fill='black')
            draw.text((2,2),label+' nominal path'+(' offscreen' if not visible else ''),fill='white')
            result.append((name+'_'+label+'_overlay',np.asarray(image)))
        depth=camera['depth_m']
        if depth is not None:
            valid=np.isfinite(depth)&(depth>0);display=np.zeros((256,256,3),np.uint8)
            display[valid]=(1+254*np.minimum(depth[valid]/3.,1.)).astype(np.uint8)[:,None]
            result.append((name+'_native_metric_depth',display))
    return result


def parse(answer, observation_ref, native, *, candidate_visible):
    if not isinstance(answer,dict) or set(answer)!=set(FIELDS):raise ValueError('point decision schema')
    if answer['observation_ref']!=observation_ref:raise ValueError('point decision observation provenance')
    if candidate_visible:
        if answer['candidate_ref']!=action_ref(native):raise ValueError('point decision candidate provenance')
    elif answer['candidate_ref'] is not None:raise ValueError('candidate hidden control leaked reference')
    if answer['mode'] not in ('absolute_point','no_edit'):raise ValueError('unregistered fallback mode')
    if answer['phase'] not in ('approach','contact','grasp','transport','place','observe','unknown'):raise ValueError('point phase')
    if answer['target_role'] not in ('interaction_target','grasp_object','place_target'):raise ValueError('point role')
    if answer['identity_status'] not in ('consistent','uncertain','contradicted'):raise ValueError('point identity')
    for key in ('confidence','phase_confidence'):
        v=answer[key]
        if type(v) not in (int,float) or not np.isfinite(v) or not 0<=v<=1:raise ValueError('point confidence')
    for key in ('object','part','reason_evidence','expected_effect','recheck'):
        if not isinstance(answer[key],str) or not answer[key].strip():raise ValueError('point observable semantics')
    # Phase handoff is a control decision, not an unsupported agent veto.
    veto=answer['mode']=='no_edit' and answer['phase']=='approach'
    validate_evidence(answer,observation_ref,native,candidate_visible,veto)
    return answer


def verification_envelope(answer, oid, native, guided):
    if not isinstance(answer,dict) or answer.get('observation_id')!=oid or answer.get('native_ref')!=action_ref(native) or answer.get('guided_ref')!=action_ref(guided):
        raise ValueError('verifier provenance mismatch')
    if answer.get('choice') not in ('native','guided') or answer.get('reason_category') not in REASONS:
        raise ValueError('verifier observable category')
    reason=answer.get('observable_reason')
    if not isinstance(reason,str) or not 5<=len(reason)<=1200:raise ValueError('verifier observable reason')
    return answer


@dataclass
class Selection:
    native: object
    selected: object
    record: dict
    context: object=None
    guard: object=None


class RuntimeLedger(ContractLedger):
    """Canonical actual-prefix mapping, recorded before the next decision.

    The sampler proposal and verifier selection are logged separately BEFORE
    execution. This ledger maps actual issued commands after stepwise handoff;
    it never presents unconsumed guided commands as executed actions.
    """
    selection_record=None
    def append(self,record):
        if record.get('event')=='selected_and_issued_prefix':
            record.update(selection_time_ns=self.selection_record['selection_time_ns'],
                          recorded_time_ns=time.time_ns(),recorded_after_consumption=True,
                          original_planned_selection_ref=self.selection_record['selected_ref'],
                          selected_semantics='actual dispatched prefix after execution-time native handoff; remaining native entries are unissued placeholders when backend_step_calls<16')
        super().append(record)


class PointAgent:
    def __init__(self,directory,instruction,planner,*,clip_m,horizon,strength=2.,
                 candidate_visible=True,feedback_visible=True):
        from pathlib import Path
        if not np.isfinite(strength) or not 0<=strength<=20:raise ValueError('point runtime strength')
        self.directory=Path(directory);self.directory.mkdir(exist_ok=False)
        self.instruction=instruction;self.planner=planner;self.clip_m=clip_m;self.horizon=horizon;self.strength=float(strength)
        self.candidate_visible=bool(candidate_visible);self.feedback_visible=bool(feedback_visible)
        if not self.candidate_visible and self.feedback_visible:raise ValueError('candidate-blind control requires feedback mask')
        self.gate=RelativeApproachOnly();self.stage=StageHysteresis();self.previous_target=None
        self.ledger=RuntimeLedger(self.directory/'ledger.jsonl');self.model_calls=0;self.failed_calls=0;self.disabled=None

    def _ask(self,prompt,views,expected,validator):
        before=self.planner.attempt_count
        try:return validator(self.planner.call(prompt,views,expected))
        except (ValueError,TypeError,KeyError,IndexError,PlannerInfrastructureFailure) as exc:
            if self.planner.attempt_count>before:self.failed_calls+=1
            if isinstance(exc,PlannerInfrastructureFailure):self.disabled='planner_infrastructure_failure'
            raise
        finally:
            if self.planner.attempt_count>before:self.model_calls+=1

    def _review_target(self,sensor,obs,step,native,oid,prompt,visible):
        return self._ask(prompt,images(sensor,visible),FIELDS,lambda x:parse(x,oid,native,candidate_visible=self.candidate_visible))

    def _lift_target(self,obs,nomination,oid):
        return lift(obs,nomination,clip_m=self.clip_m,observation_ref=oid)

    def _verify_target(self,question,sensor,native,guided,world,oid,context,metadata):
        return self._ask(question,images(sensor,{'native':native,'guided':guided},world),('observation_id','native_ref','guided_ref','choice','reason_category','observable_reason'),lambda x:verification_envelope(x,oid,native,guided))

    def _admit_verifier(self,check,oid,native,guided):
        return verify(check,observation_id=oid,native=native,guided=guided)

    def _ledger_native(self,decision,record):
        return {'decision':decision,'admission':record['reason']}

    ledger_version='robocasa_v14_point_actual_prefix_049'

    def select(self,obs,step,native,seed,query,*,closed=False,holding=False):
        # Exact off-stack bypass: no sensors, planner, sampler, ledger or RNG.
        record={'step':step,'selection_time_ns':time.time_ns(),'mode':'none','active':False,
                'reason':'native_zero_bypass','candidate_ref':None,'selected_ref':None}
        if self.strength==0:return Selection(native,native,record)
        action_ref(native);record.update(candidate_ref=action_ref(native),selected_ref=action_ref(native))
        selection=Selection(native,native,record)
        try:
            from xr1_waypoint_runtime import observation_id
            oid=observation_id({key:obs[key] for key in CAMERAS.values()},step);record['observation_ref']=oid
            quality=inspect_views({k:obs[v] for k,v in CAMERAS.items()})
            if not quality['ok']:record.update(reason='observation_quality_rejected',quality=quality);return selection
            if self.disabled or self.gate.stopped:record['reason']=self.disabled or self.gate.stopped;return selection
            # Existing conservative immediate native handoff remains stronger
            # than debounced semantic stage hypotheses.
            before=self.gate.assess(obs[STATE_KEYS[0]],obs[STATE_KEYS[3]],obs[STATE_KEYS[4]],native,closed=closed,holding=holding,phase='approach')
            if self.gate.stopped:record['reason']=before['reason'];return selection
            allocation=review_budget(step,self.horizon,self.planner.attempt_count,self.planner.max_calls)
            record['call_schedule']=allocation
            if not allocation['allowed'] or allocation['released_calls']-self.planner.attempt_count<2:
                record['reason']='paced_budget_reserves_verifier';return selection
            sensor=capture(obs,clip_m=self.clip_m)
            from xr1_rgbd_source_receipt import write as write_source
            record['sensor_receipt']=write_source(self.directory,obs,native,step=step,clip_m=self.clip_m,instruction=self.instruction)
            visible={'native':native} if self.candidate_visible else {}
            prompt=('RoboCasa MemGuide v1.4 public RGB-D point fallback. Task: '+self.instruction+'\n'
                    'Identify the first necessary CURRENT visible stage and its correct object/functional part. A later instruction object may be hidden while an earlier necessary part is visible. '
                    'Guide only the first noncontact approach. From contact, closure, holding, transport or place use native. '
                    'Nominate one actual visible functional surface pixel; never invent XYZ or a free-space offset. '
                    'All views include wrist. Red paths are nominal XYZ commands with the CURRENT camera fixed, not future images/contact/IK/collision certificates. '
                    'Depth: black invalid; gray1..255 linear0..3m, saturated3m. Original RGB is identity evidence; overlays can be occluded. '
                    'Return exactly '+json.dumps(FIELDS)+'. mode absolute_point or no_edit; phase approach/contact/grasp/transport/place/observe/unknown; '
                    'target_role interaction_target/grasp_object/place_target; identity_status consistent/uncertain/contradicted; confidence andphase_confidence0..1. '
                    'keypoint null for no_edit, otherwise {camera:left/right/wrist,pixel_xy:[x,y],image_size:[256,256],point_role:approach/grasp_contact/functional_contact}. '
                    'surface_region null for no_edit, otherwise {camera:same as keypoint,box_xyxy:[x0,y0,x1,y1]} containing that same visible part/pixel, width/height4..96nativepixels. '
                    'object/part/reason_evidence/expected_effect/recheck are observable descriptions; no claimed benchmark success. '
                    'observation_ref='+oid+';candidate_ref='+(action_ref(native) if self.candidate_visible else 'null')+'.')
            prompt+=evidence_prompt(oid,native,self.candidate_visible)
            if self.feedback_visible:prompt+='\nRecent public consumed-prefix trust evidence, not object success: '+json.dumps(self.ledger.trust_view())
            answer=self._review_target(sensor,obs,step,native,oid,prompt,visible)
            record['decision']=answer
            self.stage.update(answer['phase'] if answer['phase'] not in ('grasp','observe') else 'contact' if answer['phase']=='grasp' else 'unknown',answer['phase_confidence'],answer['reason_evidence'],contact_or_holding=closed or holding)
            self.gate.assess(obs[STATE_KEYS[0]],obs[STATE_KEYS[3]],obs[STATE_KEYS[4]],native,closed=closed,holding=holding,phase=answer['phase'],decision=answer)
            if self.gate.stopped or answer['phase']!='approach' or answer['mode']=='no_edit':record['reason']=self.gate.stopped or 'observable_agent_no_edit_or_phase';return selection
            if answer['identity_status']!='consistent' or answer['confidence']<=.6:record['reason']='identity_or_confidence_reject';return selection
            point=answer['keypoint'];region=answer['surface_region']
            if not isinstance(point,dict) or not isinstance(region,dict) or point['camera']!=region['camera']:raise ValueError('point-region identity binding')
            x,y=point['pixel_xy'];x0,y0,x1,y1=region['box_xyxy']
            if not x0<=x<=x1 or not y0<=y<=y1:raise ValueError('point outside nominated range region')
            nomination=dict(point,observation_ref=oid,phase='approach',object=answer['object'],part=answer['part'],confidence=answer['confidence'],observable_evidence=answer['reason_evidence'])
            grounded=self._lift_target(obs,nomination,oid)
            world=np.asarray(grounded['target_world_m'])
            if self.previous_target is not None:
                role,old=self.previous_target
                if role!=answer['target_role']:
                    self.gate.stopped='first_target_role_changed';record['reason']=self.gate.stopped;return selection
                if np.linalg.norm(old-world)>.15:record['reason']='target_displacement_conflict';return selection
            points,evidence=region_points(region,{k:obs[v+'_depth'] for k,v in CAMERAS.items()},self.clip_m,obs[STATE_KEYS[0]],obs[STATE_KEYS[1]])
            context={'kind':'agent_waypoints','v14_profile':PROFILE,'mode':'absolute_point','strength':self.strength,'confidence':answer['confidence'],
                     'observation_id':oid,'candidate_ref':action_ref(native),'frame':'base','phase':'approach','target_ref':grounded['target_ref'],
                     'target_base_m':grounded['target_base_m'],'entry':{'id':answer['target_role'],'center':grounded['target_base_m'],'region_points_base_m':points.tolist(),'range_evidence':evidence}}
            assessment=self.gate.assess(obs[STATE_KEYS[0]],obs[STATE_KEYS[3]],obs[STATE_KEYS[4]],native,closed=closed,holding=holding,phase='approach',context=context,decision=answer)
            record.update(approach_gate=assessment,grounding=grounded)
            if not assessment['allowed']:record['reason']='approach_'+assessment['reason'];return selection
            guided,metadata=query(context);guided=np.asarray(guided,dtype=np.float32)
            action_ref(guided)
            if not metadata.get('active') or np.max(np.abs(guided-native))>.1 or not np.array_equal(guided[0],native[0]) or not np.array_equal(guided[:,3:],native[:,3:]):record['reason']='sampler_or_protected_channel_reject';return selection
            if not self.gate.selected_clear(guided,obs[STATE_KEYS[0]],obs[STATE_KEYS[3]],obs[STATE_KEYS[4]]):record['reason']='selected_standoff_reject';return selection
            nr,gr=action_ref(native),action_ref(guided)
            question=('Verify an unexecuted guided XYZ approach against the retained native candidate for: '+self.instruction+'\n'
                      'All current RGB-D views including wrist supplied. Red paths are nominal, not future images. Cyan cross is a current surface hypothesis, not identity proof. '
                      'Confirm guided only if the correct functional part is visible and the guided approach looks better. Equivalent, ambiguous, changed phase, wrong part or invalid evidence selects native. '
                      'No task success/contact/grasp/IK/collision inference. Return exactly observation_id,native_ref,guided_ref,choice,reason_category,observable_reason. '
                      'choice guided or native;reason_category one of '+str(sorted(REASONS))+';give concrete visible evidence. '
                      f'observation_id={oid};native_ref={nr};guided_ref={gr}.')
            check=self._verify_target(question,sensor,native,guided,world,oid,context,metadata)
            approved,reason=self._admit_verifier(check,oid,native,guided)
            record.update(verifier=check,sampler=metadata,reason=reason)
            if not approved:return selection
            self.previous_target=(answer['target_role'],world.copy())
            record.update(active=True,mode='absolute_point',selected_ref=gr,context=context)
            selection.selected=guided;selection.context=context;selection.guard=RelativeExecutionGuard(context,obs,self.gate)
            return selection
        except (ValueError,TypeError,KeyError,IndexError,BudgetExhausted,TokenBudgetExhausted,PlannerInfrastructureFailure) as exc:
            record.update(reason='host_or_model_reject',error=repr(exc));return selection
        finally:
            with (self.directory/'selections.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')

    def record_consumed(self,selection,source_obs,later_obs,issued,consumed,*,source_step):
        if not 0<=consumed<=len(issued)<=16:raise ValueError('invalid consumption receipt')
        if not issued:return None
        actual=np.asarray(issued,dtype=np.float32)
        if actual.shape!=(len(issued),12) or not np.isfinite(actual).all():raise ValueError('invalid actual commands')
        plan=np.asarray(selection.native,dtype=np.float32).copy();plan[:len(issued)]=actual
        active=bool(consumed and np.any(actual[:consumed]!=selection.native[:consumed]))
        record=selection.record;decision=dict(record.get('decision') or {})
        decision.update(target_id=decision.get('target_role'),label=decision.get('object'),mode='none' if decision.get('mode')=='no_edit' else 'G1')
        guide=dict(record.get('sampler') or {},active=active,mode='G1' if active else 'none',guidance_mode='absolute_point' if active else 'none',
                   waypoints_m=[selection.context['target_base_m']] if selection.context else None)
        self.ledger.selection_record=record
        self.ledger.begin(step=source_step,native=self._ledger_native(decision,record),guide=guide,candidate=selection.native,selected=plan,issued_steps=16,observation_ref=record.get('observation_ref'),candidate_visible=self.candidate_visible,version=self.ledger_version)
        state=lambda obs,k:np.asarray(obs[k]).tolist()
        summary={key:state(obs,name) for key,obs,name in [('ee_base_before',source_obs,STATE_KEYS[0]),('ee_base_after',later_obs,STATE_KEYS[0]),('base_before',source_obs,STATE_KEYS[3]),('base_after',later_obs,STATE_KEYS[3]),('base_quat_before',source_obs,STATE_KEYS[4]),('base_quat_after',later_obs,STATE_KEYS[4])]}
        update=self.ledger.observe(step=source_step+consumed,observation_ref='public_observation@'+str(source_step+consumed),summary=summary,backend_step_calls=len(issued))
        update.update(actual_guidance_mode=guide['guidance_mode'],actual_changed_steps=int(np.any(actual[:consumed]!=selection.native[:consumed],axis=-1).sum()),original_sampler_selected_ref=record.get('selected_ref'))
        with (self.directory/'consumed_receipts.jsonl').open('a') as f:f.write(json.dumps(update,allow_nan=False)+'\n')
        return update

    def metrics(self):
        return {'agent_calls':self.model_calls,'agent_failed_calls':self.failed_calls,
                'agent_call_failure_rate':self.failed_calls/self.model_calls if self.model_calls else None,
                'planner':self.planner.metrics() if self.planner is not None else {'calls':0,'attempts':0,'input_tokens':0,'output_tokens':0},'comparison_enabled':False,'active_profile':'v1.4 absolute point fallback',
                'scope':'Public-only; no independent IK/collision. API/semantic validity is not task success.'}
