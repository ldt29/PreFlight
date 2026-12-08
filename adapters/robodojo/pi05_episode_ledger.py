"""Prepared public-observation ledger, not yet installed in any actor.

Records suggestions and a separate, narrow observed-TCP geometry hypothesis.
The caller supplies TCPs computed from public joints/calibration/public FK.
No evaluator outcome or simulator object state is accepted by this API.
"""
import copy
import hashlib
import json
from pathlib import Path
import numpy as np
from pi05_contract_record import GeometryEvidence, suggestion


def _array_hash(value):
    a = np.ascontiguousarray(value)
    return {'sha256': hashlib.sha256(a.tobytes()).hexdigest(), 'shape': list(a.shape), 'dtype': str(a.dtype)}


def _root_matrix(pose):
    p=np.asarray(pose,dtype=float);q=p[3:]/np.linalg.norm(p[3:]);w,x,y,z=q
    m=np.eye(4);m[:3,3]=p[:3]
    m[:3,:3]=[[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],
               [2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],
               [2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]]
    return m


class EpisodeLedger:
    def __init__(self, output, *, version, episode_id, emit, policy_metadata):
        self.output = Path(output)
        self.frames = self.output / 'public_observations';self.frames.mkdir(exist_ok=False)
        self.version, self.episode_id, self.emit = version, episode_id, emit
        self.policy_metadata = copy.deepcopy(policy_metadata)
        self.geometry = GeometryEvidence()
        self.pending_arm = {}
        self.pending_fallback = {}
        self.fallback_counts = {}
        self.current = None
        self.recent = []

    def capture(self, chunk, *, rgb, state, calibration, tcp_world_m):
        if type(chunk) is not int or chunk < 0:
            raise ValueError('nonnegative chunk required')
        color = np.asarray(rgb);q = np.asarray(state)
        if color.ndim != 3 or color.shape[-1] != 3 or color.dtype != np.uint8 or q.shape != (14,) or not np.isfinite(q).all():
            raise ValueError('invalid public observation')
        # Re-encode only JSON-safe public camera/robot calibration, never object state.
        keys = {'intrinsic', 'camera_to_world', 'left_root_world_wxyz', 'right_root_world_wxyz'}
        if not isinstance(calibration, dict) or not keys <= set(calibration):
            raise ValueError('public calibration missing')
        cal = {k: np.asarray(calibration[k], dtype=float) for k in keys}
        if any(not x.size or not np.isfinite(x).all() for x in cal.values()):
            raise ValueError('nonfinite public calibration')
        if cal['intrinsic'].shape != (3,3) or cal['camera_to_world'].shape != (4,4) or any(cal[k].shape != (7,) for k in ('left_root_world_wxyz','right_root_world_wxyz')):
            raise ValueError('public calibration shape mismatch')
        camera = cal['camera_to_world']
        if not np.allclose(camera[3], [0,0,0,1], atol=1e-6) or not np.allclose(camera[:3,:3].T @ camera[:3,:3], np.eye(3), atol=1e-4) or not np.isclose(np.linalg.det(camera[:3,:3]),1.,atol=1e-4):
            raise ValueError('invalid public camera world transform')
        if any(not np.isclose(np.linalg.norm(cal[k][3:]),1.,atol=1e-4) for k in ('left_root_world_wxyz','right_root_world_wxyz')):
            raise ValueError('invalid public robot root orientation')
        tcp = {a: np.asarray(tcp_world_m[a], dtype=float) for a in ('left','right')}
        if any(x.shape != (3,) or not np.isfinite(x).all() for x in tcp.values()):
            raise ValueError('invalid public-FK TCP')
        path = self.frames / ('frame_%04d.npz' % chunk)
        with path.open('xb') as stream:
            np.savez_compressed(stream, rgb=color, state=q, **cal,
                                left_tcp_world_m=tcp['left'], right_tcp_world_m=tcp['right'])
        calibration_hash = hashlib.sha256(json.dumps({k: cal[k].tolist() for k in sorted(cal)},sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
        ref = {'chunk': chunk, 'rgb': _array_hash(color), 'state': _array_hash(q),
               'calibration_sha256': calibration_hash,
               'public_geometry_file': str(path),
               'public_geometry_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
               'frame': 'RoboDojo env0 public fixed-world calibration',
               'capture_clock': 'at_action_selection; sensor capture timestamp unavailable'}
        for decision_id, old in list(self.pending_arm.items()):
            adjacent = chunk == old['chunk'] + 1
            consumed_support = (not old.get('execution_attestation_required',False) or
                                old.get('changed_consumed',0)>0)
            outcome = self.geometry.observe(decision_id, current_world_m=tcp[old['arm']] if adjacent else None,
                        frame_ref=ref['frame'] if adjacent else None, observation_ref=ref, frame_attested=adjacent and consumed_support)
            if old.get('execution_attestation_required',False):
                outcome['execution_consumption']={k:old.get(k) for k in ('changed_consumed','consumed','execution_archive_sha256')}
            self.emit({'event': 'contract_observed_outcome', **outcome})
            self.recent.append(outcome);self.recent=self.recent[-8:]
            del self.pending_arm[decision_id]
        for decision_id, old in list(self.pending_fallback.items()):
            key=old['key'];before=self.fallback_counts.get(key,dict(supported=0,contradicted=0,inconclusive=0)).copy()
            after=before.copy();after['inconclusive']+=1;self.fallback_counts[key]=after.copy()
            outcome={'event':'contract_observed_outcome','decision_id':decision_id,'relation':'inconclusive',
                     'claim':'native fallback/reobserve; no positive object or geometry effect asserted',
                     'previous_observation_ref':old['observation_ref'],'observation_ref':copy.deepcopy(ref),
                     'recheck_trigger_observed':chunk==old['chunk']+1,
                     'trust':{'key':key,'before':before,'after':after,'kind':'fallback observation bookkeeping; never positive object/geometry support'},
                     'scope':'later public observation linked; no inferred native-policy task effect, grasp, contact, safety or causal benefit'}
            self.emit(outcome);self.recent.append(outcome);self.recent=self.recent[-8:]
            del self.pending_fallback[decision_id]
        self.current = {'chunk': chunk, 'ref': ref, 'tcp': tcp, 'roots': {a:_root_matrix(cal[a+'_root_world_wxyz']) for a in ('left','right')}}
        self.emit({'event': 'contract_public_observation', 'observation_ref': ref})
        return copy.deepcopy(ref)

    def record(self, report):
        chunk = report['chunk']
        if self.current is None or self.current['chunk'] != chunk:
            raise ValueError('suggestion not bound to current public observation')
        action_path = self.output / ('chunk_%04d.npz' % chunk)
        with np.load(action_path, allow_pickle=False) as z:
            c, noise, selected = z['candidate'], z['noise'], z['selected_physical']
            if c.ndim != 3 or selected.ndim != 2 or selected.shape[1] != 14 or not all(np.isfinite(x).all() for x in (c,noise,selected)):
                raise ValueError('invalid bound action archive')
            candidate_ref = {'file': str(action_path), 'file_sha256': hashlib.sha256(action_path.read_bytes()).hexdigest(),
                             'candidate': _array_hash(c), 'noise': _array_hash(noise),
                             'policy': copy.deepcopy(self.policy_metadata)}
            if 'candidate_physical_native' in z and 'policy_state' in z:
                candidate_ref.update(physical_native=_array_hash(z['candidate_physical_native']),
                                     transformed_policy_state=_array_hash(z['policy_state']),
                                     physical_decode='installed policy._output_transform; native dtype preserved')
            action_ref = {'file': str(action_path), 'selected': _array_hash(selected),
                          'issued_prefix': len(selected), 'consumed_prefix': None,
                          'consumption_scope': 'join evaluator-side dispatch receipts offline; never infer consumption from issue or nominal suffix'}
            if report.get('execution_profile') is True:
                action_ref.update(queued_prefix=len(selected),issued_prefix=None,
                    selected_scope='sampled prefix before execution-time native handoff',
                    consumption_scope='join runtime execution_prefix_complete and native dispatcher receipts for actual issued/consumed counts, effective commands and hashes; queued is not native issued')
        r = suggestion(report, version=self.version, episode_id=self.episode_id,
                       observation_ref=self.current['ref'], candidate_ref=candidate_ref, action_ref=action_ref,
                       candidate_visible=report.get('mode') != 'observation_guidance')
        r['recheck']['trigger'] = 'next_action_selection_public_observation'
        action = report.get('agent_tcp_action')
        if r['decision_kind'] == 'guide' and isinstance(action,dict):
            arm = r['target']['arm']
            if arm not in ('left','right'):
                raise ValueError('guided arm missing')
            start_base=np.asarray(action.get('tcp_start_base_m'),dtype=float)
            delta=np.asarray(action.get('tcp_delta_base_m'),dtype=float)
            goal=np.asarray(action.get('tcp_goal_world_m'),dtype=float)
            if any(x.shape!=(3,) or not np.isfinite(x).all() for x in (start_base,delta,goal)):
                raise ValueError('complete finite TCP-action frame provenance required')
            root=self.current['roots'][arm]
            if not np.allclose((root@np.r_[start_base,1.])[:3],self.current['tcp'][arm],rtol=0,atol=1e-5) or not np.allclose((root@np.r_[start_base+delta,1.])[:3],goal,rtol=0,atol=1e-5):
                raise ValueError('TCP action differs from bound public-frame start/offset')
            r['target']['public_frame_binding']={'checked':True,'numeric_tolerance_m':1e-5,'scope':'record provenance in float32-derived kinematics; not object identity or collision assurance'}
            key = str(r['target']['role_hypothesis']) + '/' + arm + '/TCP-distance-to-goal'
            self.geometry.begin(r['decision_id'], key, start_world_m=self.current['tcp'][arm],
                                goal_world_m=action['tcp_goal_world_m'], frame_ref=self.current['ref']['frame'],
                                observation_ref=self.current['ref'])
            self.pending_arm[r['decision_id']] = {'arm': arm, 'chunk': chunk,
                'execution_attestation_required':report.get('execution_profile') is True}
        else:
            self.pending_fallback[r['decision_id']]={'chunk':chunk,'observation_ref':copy.deepcopy(self.current['ref']),
                'key':str(r['target']['role_hypothesis'])+'/'+str(r['target']['arm'])+'/fallback:'+str(report.get('admission'))}
        self.emit({'event': 'contract_suggestion', **r})
        return r

    def attest_consumption(self, receipt):
        consumed, changed = receipt['consumed'], receipt['changed_consumed']
        if type(consumed) is not int or type(changed) is not int or not 0<=changed<=consumed:
            raise ValueError('explicit consumed-prefix accounting required')
        for decision_id, old in self.pending_arm.items():
            if old['chunk']==receipt['chunk']:
                if 'changed_consumed' in old:raise ValueError('duplicate execution attestation')
                old.update(changed_consumed=changed,consumed=consumed,
                           execution_archive_sha256=receipt['archive_sha256'])
                self.emit({'event':'contract_execution_consumption','decision_id':decision_id,
                           'chunk':receipt['chunk'],'changed_consumed':changed,'consumed':consumed,
                           'execution_archive_sha256':receipt['archive_sha256']})

    def feedback(self):
        return {'recent_geometry_outcomes': copy.deepcopy(self.recent),
                'geometry_evidence_counts': copy.deepcopy(self.geometry.counts),
                'fallback_evidence_counts': copy.deepcopy(self.fallback_counts),
                'pending': self.geometry.unresolved()+[{'decision_id':k,'relation':'pending','trust_updated':False} for k in self.pending_fallback],
                'scope': 'episode-local evidence for observed robot TCP distance to a suggested goal only; not evidence for model-written object effects, grasp, contact, safety, causal benefit or task completion. Inconclusive is not positive support. Counts alone cannot veto guidance.'}
