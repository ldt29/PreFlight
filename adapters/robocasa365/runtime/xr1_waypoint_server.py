# Copyright (C) 2026 Xiaomi Corporation.
import pickle
import json
import os
from pathlib import Path
import socket
import struct
import time
import argparse
import traceback

import torch
from tqdm import tqdm
from transformers import AutoModel

GUIDE_LIBRARY_PATH = os.environ.get('MG_XR1_GUIDE_LIBRARY_PATH', str(Path(__file__).resolve().parents[1] / 'guide'))


class Server:
    def __init__(self, model_path, host, port, attn_implementation="flash_attention_2"):
        self.host = host
        self.port = port

        print("Loading model...")
        self.model = AutoModel.from_pretrained(model_path, trust_remote_code=True, attn_implementation=attn_implementation, dtype=torch.bfloat16).cuda().to(torch.bfloat16)
        self.model.requires_grad_(False)
        self.model.eval()
        if any(module.training for module in self.model.modules()):
            raise RuntimeError("model contains a training-mode module")
        print("INFERENCE_CONTRACT " + json.dumps({"model_path": str(Path(model_path).resolve()), "training": self.model.training, "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad), "attention": attn_implementation, "dtype": "bfloat16"}), flush=True)
        print("Model loaded.")

    def _recv_all(self, conn, length):
        data = b""
        while len(data) < length:
            packet = conn.recv(length - len(data))
            if not packet:
                return None
            data += packet
        return data

    def serve(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server_socket:
            server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server_socket.bind((self.host, self.port))
            server_socket.listen(1)
            print(f"Server running on {self.host}:{self.port}...")

            while True:
                conn, addr = server_socket.accept()

                try:
                    request_count = 0
                    with tqdm(desc="Processing Requests", unit=" req") as pbar:
                        while True:
                            data_len_bytes = self._recv_all(conn, 4)
                            if not data_len_bytes:
                                break
                            data_len = struct.unpack(">I", data_len_bytes)[0]

                            data = self._recv_all(conn, data_len)
                            if not data:
                                break

                            tic = time.time()

                            input_data = pickle.loads(data)
                            guide_context = input_data.pop('guide_context', None)
                            waypoint_observation_id = input_data.pop('waypoint_observation_id', None)
                            action_noise_seed = input_data.pop("action_noise_seed", None)
                            if action_noise_seed is not None:
                                torch.manual_seed(int(action_noise_seed))
                                torch.cuda.manual_seed_all(int(action_noise_seed))
                            robot_type = input_data["task_id"]
                            data = {key: (value.to(device=self.model.device, dtype=self.model.dtype) if isinstance(value, torch.Tensor) and value.is_floating_point() else value.to(device=self.model.device) if isinstance(value, torch.Tensor) else value) for key, value in input_data.items()}

                            with torch.inference_mode():
                                outputs = self.model(**data)
                            if os.environ.get('GUIDE_PARITY_OUT') and not os.path.exists(os.environ['GUIDE_PARITY_OUT']):
                                import sys
                                sys.path.insert(0,GUIDE_LIBRARY_PATH)
                                from isolated_xr1 import IsolatedXR1
                                from guided_xr1 import GuidedXR1
                                from guide_conditioning import Condition
                                if action_noise_seed is None:raise ValueError('parity requires native explicit action seed')
                                before_cpu=torch.get_rng_state().clone();before_cuda=torch.cuda.get_rng_state().clone()
                                reference=IsolatedXR1(self.model).infer(data,int(action_noise_seed)).actions
                                null=GuidedXR1(self.model).infer(data,int(action_noise_seed),cond=None,strength=1.).actions
                                zero=GuidedXR1(self.model).infer(data,int(action_noise_seed),cond=Condition(),strength=0.).actions
                                repeat=IsolatedXR1(self.model).infer(data,int(action_noise_seed)).actions
                                comparisons={'native_vs_isolated':torch.equal(outputs.actions,reference),'isolated_vs_null':torch.equal(reference,null),'isolated_vs_zero':torch.equal(reference,zero),'isolated_repeat':torch.equal(reference,repeat),'cpu_rng_restored':torch.equal(before_cpu,torch.get_rng_state()),'cuda_rng_restored':torch.equal(before_cuda,torch.cuda.get_rng_state())}
                                with open(os.environ['GUIDE_PARITY_OUT'],'x') as f:json.dump({'status':'PASS' if all(comparisons.values()) else 'FAIL','comparisons':comparisons,'seed':int(action_noise_seed),'shape':list(reference.shape),'checkpoint':'3a6d0293bfa90759d34a7fc48c2c62413cd7bcf4'},f,indent=2)
                                if not all(comparisons.values()):raise RuntimeError('full checkpoint GUIDE parity failed')
                            if os.environ.get('GUIDE_ACTIVE_SMOKE_OUT') and not os.path.exists(os.environ['GUIDE_ACTIVE_SMOKE_OUT']):
                                import sys
                                sys.path.insert(0,GUIDE_LIBRARY_PATH)
                                from guided_xr1 import GuidedXR1
                                from guide_conditioning import Condition
                                from xr1_ee_decoder import decode_ee_path
                                if action_noise_seed is None:raise ValueError('active smoke requires explicit seed')
                                mask=torch.zeros_like(data['action_mask'],dtype=torch.bool);mask[:,-1,:3]=True
                                values=torch.zeros_like(data['action_mask']);values[:,-1,:3]=.125
                                guided=GuidedXR1(self.model)
                                g2=guided.infer(data,int(action_noise_seed),Condition(mask=mask,values=values),mode='G2',strength=1.,confidence=1.).actions
                                start=data['state'][..., -1,:3].detach().float()
                                path=lambda x:decode_ee_path(x,start,0.,1.,.22019056029085984)
                                target=start+torch.tensor([.05,0,0],device=start.device)
                                g1=guided.infer(data,int(action_noise_seed),Condition(target=target,path=path),mode='G1',strength=20.,confidence=1.).actions
                                checks={'g2_projection':bool(torch.allclose(g2[mask].float(),values[mask].float(),atol=.003,rtol=0)),'g1_finite':bool(torch.isfinite(g1).all()),'g1_changed_actions':not torch.equal(g1,outputs.actions),'g2_changed_actions':not torch.equal(g2,outputs.actions),'activation_logged':bool(guided.last_guidance['active'])}
                                with open(os.environ['GUIDE_ACTIVE_SMOKE_OUT'],'x') as f:json.dump({'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks,'seed':int(action_noise_seed),'note':'Isolated active-path smoke with synthetic target; baseline actions are returned to simulator.'},f,indent=2)
                                if not all(checks.values()):raise RuntimeError('full checkpoint active GUIDE smoke failed')

                            # Run self-waypoint identity diagnostics without
                            # returning guided actions to the simulator.
                            identity_out=os.environ.get('MEMGUIDE_IDENTITY_OUT')
                            if identity_out and not os.path.exists(identity_out):
                                import sys
                                sys.path.insert(0,GUIDE_LIBRARY_PATH)
                                from guided_xr1 import GuidedXR1
                                from isolated_xr1 import IsolatedXR1
                                from guide_conditioning import Condition
                                from xr1_ee_decoder import decode_ee_path
                                base=IsolatedXR1(self.model).infer(data,int(action_noise_seed)).actions
                                native_exact=bool(torch.equal(outputs.actions,base));mask=torch.zeros_like(base,dtype=torch.bool);mask[...,:3]=True
                                probe=GuidedXR1(self.model);results={}
                                for name,m in [('all_translation',mask),('last_translation',mask & (torch.arange(mask.shape[-2],device=mask.device).view(1,-1,1)==mask.shape[-2]-1))]:
                                    for strength in (.5,1.):
                                        result=probe.infer(data,int(action_noise_seed),Condition(mask=m,values=base.detach().clone()),mode='G2',strength=strength,confidence=1.).actions
                                        diff=(result.float()-base.float()).abs();results[name+'_'+str(strength)]={'max_abs_all':float(diff.max().item()),'max_abs_masked':float(diff[m].max().item()),'max_abs_unmasked':float(diff[~m].max().item()),'mean_abs':float(diff.mean().item())}
                                start=data['state'][...,-1,:3].float();path=decode_ee_path(base.float(),start,0.,1.,.22019056029085984);delta=(path[...,-1,:]-start).detach()
                                repeat=(delta/(.05*.22019056029085984*base.shape[-2])).clamp(-.3,.3);synthetic=torch.zeros_like(base);synthetic[...,:3]=repeat.unsqueeze(-2).to(base.dtype)
                                from g2_waypoint import waypoint_condition
                                fixed_condition,fixed_detail=waypoint_condition(base,start,path[...,-1,:])
                                fixed=base if fixed_condition is None else probe.infer(data,int(action_noise_seed),fixed_condition,mode='G2',strength=1.,confidence=1.).actions
                                results['corrected_self_waypoint']={'exact_equal':bool(torch.equal(fixed,base)),'max_abs_all':float((fixed.float()-base.float()).abs().max().item()),'reason':fixed_detail['reason']}
                                with open(identity_out,'x') as f:json.dump({'native_equals_isolated':native_exact,'shape':list(base.shape),'results':results,'mean_abs_current_waypoint_to_native_translation':float((synthetic[...,:3].float()-base[...,:3].float()).abs().mean().item()),'target_equals_native_decoded_endpoint':path[...,-1,:].flatten().tolist(),'start_base':start.flatten().tolist(),'seed':int(action_noise_seed),'normalization':'checkpoint identity; verify independently'},f,indent=2)
                            guide_metadata={'active':False,'reason':'no_target_or_no_coarse_waypoint'}
                            if guide_context is not None and guide_context.get('v14_profile') == 'robocasa_v14_clean_comparison_041':
                                import sys
                                sys.path.insert(0,GUIDE_LIBRARY_PATH)
                                from isolated_xr1 import IsolatedXR1
                                from xr1_v14_guidance import Sampler, candidates
                                isolated=IsolatedXR1(self.model)
                                if guide_context.get('operation') == 'sample_candidates':
                                    if guide_context.get('observation_id') != waypoint_observation_id or not waypoint_observation_id:
                                        raise ValueError('v14 sampling observation reference')
                                    draws=candidates(isolated,data,outputs,int(action_noise_seed),guide_context['candidate_seeds'])
                                    guide_metadata={'active':False,'reason':'unexecuted_K4_candidates','v14_profile':guide_context['v14_profile'],'candidates':draws}
                                else:
                                    outputs,guide_metadata=Sampler(self.model,isolated).infer(data,int(action_noise_seed),outputs,guide_context,waypoint_observation_id)
                            elif guide_context is not None and guide_context.get("point_tool_profile") == "v3_basis_g1_point_fixed_v1":
                                import sys
                                sys.path.insert(0, GUIDE_LIBRARY_PATH)
                                from guided_xr1 import GuidedXR1
                                from xr1_g1_point_tool import infer as point_infer
                                outputs,guide_metadata=point_infer(GuidedXR1(self.model),data,int(action_noise_seed),outputs,guide_context,waypoint_observation_id)
                            elif guide_context is not None and guide_context.get("kind") == "agent_waypoints":
                                import sys
                                sys.path.insert(0,str(Path(__file__).resolve().parent))
                                sys.path.insert(0, GUIDE_LIBRARY_PATH)
                                from guided_xr1 import GuidedXR1
                                from xr1_agent_waypoint_condition import build
                                from xr1_waypoint_feedback import metadata as waypoint_feedback_metadata
                                try:
                                    strength=float(guide_context.get("strength",0.))
                                    confidence=float(guide_context.get("confidence",0.))
                                    if not 0. <= strength <= 20. or not 0. <= confidence <= 1.:
                                        raise ValueError("strength_or_confidence_out_of_bounds")
                                    if action_noise_seed is None:raise ValueError("missing_action_seed")
                                    start=data["state"][..., -1,:3].detach().float()
                                    if start.shape != (1,3):raise ValueError("expected_single_batch_ee")
                                    condition,detail=build(guide_context.get("proposal"),start[0].cpu().tolist(),observation_id=guide_context.get("observation_id"),current_observation_id=waypoint_observation_id,execution_horizon=guide_context.get("execution_horizon"))
                                    guided=GuidedXR1(self.model)
                                    native_outputs=outputs
                                    from xr1_bounded_retry import infer as bounded_infer
                                    outputs,retry_detail=bounded_infer(guided,data,int(action_noise_seed),condition,native_outputs,strength,confidence,execution_horizon=detail["execution_horizon"])
                                    selected=bool(retry_detail.get("selected_guidance",True))
                                    guide_metadata={**guided.last_guidance,**detail,**waypoint_feedback_metadata(detail),**retry_detail,"active":bool(guided.last_guidance["active"] and selected),"source":"agent_waypoints","reason":"active" if selected and guided.last_guidance["active"] else "no_nominal_improvement"}
                                except (ValueError,TypeError,KeyError,IndexError) as exc:
                                    guide_metadata={"active":False,"reason":"waypoint_rejected","error":str(exc)[:200]}
                            elif guide_context is not None and guide_context.get('kind') == 'relative_candidate_edit':
                                import sys, hashlib
                                import numpy as np
                                sys.path.insert(0, str(Path(__file__).resolve().parent))
                                sys.path.insert(0, GUIDE_LIBRARY_PATH)
                                from guided_xr1 import GuidedXR1
                                from xr1_relative_edit import parse, candidate_hash, condition, nominal_path
                                from xr1_relative_sampler import infer as relative_infer
                                try:
                                    native = outputs
                                    original = native.actions[0, :, :12].detach().float().cpu().numpy()
                                    if candidate_hash(original) != guide_context.get('candidate_ref'):
                                        raise ValueError('relative_native_candidate_mismatch')
                                    if action_noise_seed != guide_context.get('candidate_seed'):
                                        raise ValueError('relative_native_noise_mismatch')
                                    raw_state = input_data['state']
                                    if isinstance(raw_state, torch.Tensor):
                                        raw_state = raw_state.detach().float().cpu().numpy()
                                    wire_state = np.asarray(raw_state, dtype=np.float32)[0, -1, :14]
                                    current_state = np.asarray(guide_context['public_state14'], dtype=np.float32)
                                    if current_state.shape != (14,) or not np.isfinite(current_state).all() or hashlib.sha256(np.ascontiguousarray(current_state).tobytes()).hexdigest() != guide_context.get('public_state_ref'):
                                        raise ValueError('relative_public_state_mismatch')
                                    # Frozen processing_mibot.py explicitly passes state through in bfloat16.
                                    # Client separately attests the original float32 state before that conversion.
                                    expected_wire = torch.as_tensor(current_state).to(torch.bfloat16).float().cpu().numpy()
                                    if not np.array_equal(wire_state, expected_wire):
                                        raise ValueError('relative_public_to_wire_state_transform_mismatch')
                                    offset, calibration = parse(guide_context['proposal'], waypoint_observation_id, original,
                                                                hand_rotvec_base_rad=current_state[3:6])
                                    if calibration['sha256'] != guide_context['calibration']['sha256'] or not np.allclose(offset, guide_context['offset_base_m'], atol=1e-10, rtol=0):
                                        raise ValueError('relative_transform_mismatch')
                                    start = current_state[:3]
                                    if not np.array_equal(start, np.asarray(guide_context['ee_base_m'], dtype=np.float32)):
                                        raise ValueError('relative_current_ee_mismatch')
                                    strength = float(guide_context['strength']); confidence = float(guide_context['confidence'])
                                    if not 0 <= strength <= 20 or not 0 <= confidence <= 1:
                                        raise ValueError('relative_strength_or_confidence')
                                    cond, detail = condition(original, start, offset)
                                    from xr1_relative_calibration import GOAL_WEIGHT
                                    cond.goal_weight=GOAL_WEIGHT
                                    detail['goal_weight']=GOAL_WEIGHT
                                    detail['cost_scale_source']='v1 inference-only public-input dose calibration; not episode success tuning'
                                    if detail['target_action_sha256'] != guide_context['target_action_record']['target_action_sha256']:
                                        raise ValueError('relative_target_action_mismatch')
                                    guided = GuidedXR1(self.model)
                                    outputs, retry = relative_infer(guided, data, int(action_noise_seed), cond, native, strength, confidence)
                                    selected = outputs.actions[0, :, :12].detach().float().cpu().numpy()
                                    realized = nominal_path(selected, start) - nominal_path(original, start)
                                    guide_metadata = {**guided.last_guidance, **detail, **retry,
                                        'active': bool(guided.last_guidance['active'] and retry['selected_guidance']),
                                        'source': 'relative_candidate_edit', 'reason': 'active' if retry['selected_guidance'] else 'no_nominal_improvement',
                                        'observation_id': waypoint_observation_id, 'public_state_ref': guide_context['public_state_ref'],
                                        'wire_state_ref': hashlib.sha256(np.ascontiguousarray(wire_state).tobytes()).hexdigest(),
                                        'public_to_wire_state_transform': 'verified frozen processor float32-to-bfloat16 conversion',
                                        'requested_offset_cm': guide_context['proposal']['offset_cm'],
                                        'calibration_ref': calibration['sha256'],
                                        'requested_offset_frame': guide_context['proposal']['frame'],
                                        'requested_offset_norm_m': float(np.linalg.norm(offset)),
                                        'sampled_action': selected.tolist(), 'sampled_action_sha256': candidate_hash(selected),
                                        'realized_nominal_endpoint_offset_base_m': realized[-1].tolist(),
                                        'realized_nominal_max_path_offset_m': float(np.max(np.linalg.norm(realized, axis=-1)))}
                                except (ValueError, TypeError, KeyError, IndexError) as exc:
                                    guide_metadata = {'active': False, 'source': 'relative_candidate_edit', 'reason': 'relative_edit_rejected', 'error': str(exc)[:200]}
                            elif guide_context is not None and guide_context.get("entry") is not None:
                                import sys
                                sys.path.insert(0,GUIDE_LIBRARY_PATH)
                                from guided_xr1 import GuidedXR1
                                from guide_conditioning import Condition
                                from xr1_ee_decoder import decode_ee_path
                                from g2_waypoint import waypoint_condition,plausible_target
                                from distance_schedule import distance_factor as schedule_factor
                                entry=guide_context['entry'];target=torch.as_tensor(entry['center'],device=self.model.device,dtype=torch.float32)
                                if target.shape!=(3,) or not torch.isfinite(target).all():raise ValueError('invalid observation target')
                                target=target+torch.tensor([0.,0.,.08],device=target.device)
                                start=data['state'][..., -1,:3].detach().float();mode=guide_context['mode'];guided=GuidedXR1(self.model);detail={}
                                distance=float(torch.linalg.vector_norm(target-start,dim=-1).mean().item()); distance_factor=schedule_factor(distance) if guide_context.get('distance_schedule',False) else 1.0
                                if not plausible_target(entry):
                                    guide_metadata={'active':False,'reason':'robot_body_exclusion','confidence':entry['confidence'],'target':target.tolist()}
                                else:
                                    if mode=='G1':condition=Condition(target=target,path=lambda x:decode_ee_path(x,start,0.,1.,.22019056029085984))
                                    elif mode=='G2':condition,detail=waypoint_condition(outputs.actions,start,target)
                                    else:raise ValueError('invalid GUIDE mode')
                                    if condition is not None:
                                        outputs=guided.infer(data,int(action_noise_seed),condition,mode=mode,strength=float(guide_context['strength'])*distance_factor,confidence=float(entry['confidence']),c0=float(guide_context['c0']))
                                        guide_metadata={**guided.last_guidance,**detail,'target':target.tolist(),'source':entry['source'],'last_seen_step':entry['last_seen_step'],'requested_mode':guide_context.get('requested_mode',mode),'fallback':mode!=guide_context.get('requested_mode',mode),'target_ee_distance_m':distance,'distance_factor':distance_factor,'distance_schedule':bool(guide_context.get('distance_schedule',False)),'reason':'active' if guided.last_guidance['active'] else 'zero_effective_strength'}
                                    else:guide_metadata={'active':False,**detail,'target':target.tolist(),'confidence':entry['confidence']}
                            response = pickle.dumps({"actions": outputs.actions.cpu(),
                                                     "metadata": {"action_noise_seed": action_noise_seed,"guide":guide_metadata}})
                            conn.sendall(struct.pack(">I", len(response)) + response)

                            toc = time.time()
                            request_count += 1
                            pbar.update(1)
                            pbar.set_postfix(
                                {
                                    "avg_time": f"{(toc - tic) * 1000:.2f}ms",
                                }
                            )

                except Exception as e:
                    print(f"Error handling connection: {e}")
                    traceback.print_exc()
                finally:
                    conn.close()


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        help="Path to the model dir.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=10086,
    )
    parser.add_argument(
        "--attn-implementation",
        type=str,
        default="flash_attention_2",
        choices=("flash_attention_2", "sdpa", "eager"),
        help="Attention backend; sdpa/eager support runtimes without a compatible flash-attn build.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    server = Server(model_path=args.model, host=args.host, port=args.port, attn_implementation=args.attn_implementation)
    server.serve()
