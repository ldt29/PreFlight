"""Observation-only robot primitives for Panda-Omron RoboCasa365.

The evaluator owns the environment; code cells receive only Robo's public API.
The benchmark reward is accumulated privately and is never returned by H.
"""
from __future__ import annotations

import collections
import copy
import hashlib
import math
import time
import os

import numpy as np
from scipy.spatial.transform import Rotation

CAMERAS = {
    "left": "video.robot0_agentview_left",
    "right": "video.robot0_agentview_right",
    "wrist": "video.robot0_eye_in_hand",
}

def validate_visual_check(question, cameras=('left','right','wrist')):
    if not isinstance(question,str) or not question.strip() or len(question)>500:
        raise ValueError('a bounded visual question is required')
    if isinstance(cameras,str):cameras=[cameras]
    cameras=list(cameras)
    if not cameras or any(c not in CAMERAS for c in cameras):raise ValueError('invalid cameras')
    return cameras

STATE_KEYS = (
    "state.end_effector_position_relative", "state.end_effector_rotation_relative",
    "state.gripper_qpos", "state.base_position", "state.base_rotation",
)


class EnvironmentInfrastructureFailure(BaseException):
    """Abort the consumed episode without returning environment details to the planner."""


class EpisodeEnd(BaseException):
    """Internal budget/diagnostic stop; never contains a success flag."""


def allowed_observation(obs):
    result = {}
    for key in (*CAMERAS.values(), *STATE_KEYS):
        value = np.array(obs[key], copy=True)
        if not np.isfinite(value).all():
            raise ValueError(f"non-finite policy observation {key}")
        result[key] = value
    # Optional robot proprioception only; not part of the frozen VLA state vector.
    for key in ("state.robot_joint_position","state.robot_joint_velocity"):
        if key in obs:
            value=np.asarray(obs[key])
            if value.shape!=(7,) or not np.isfinite(value).all():raise ValueError("invalid public robot joint observation")
            result[key]=np.array(value,copy=True)
    for key in (CAMERAS["left"]+"_depth", CAMERAS["right"]+"_depth", CAMERAS["wrist"]+"_depth"): 
        if key in obs:
            value=np.array(obs[key],copy=True)
            # Keep invalid depth as unavailable evidence; each depth consumer must reject it.
            result[key]=value
    return result


def feedback_state_snapshot(obs):
    """Copy only the proprioception consumed by the subsequent feedback record."""
    return {key: np.array(obs[key], copy=True) for key in STATE_KEYS}


def _history(q, length=4, interval=2):
    items = list(q)
    return np.stack([items[max(0, len(items)-1-(length-1-i)*interval)] for i in range(length)])


class _PrivateScorer:
    """Evaluator-side accounting; H receives no result until the episode ends."""
    def __init__(self, diagnostic):
        self._diagnostic, self._last, self._ever = diagnostic, False, False
        self._after_takeover, self._ever_after_takeover = False, False

    def observe(self, info):
        self._last = bool(info.get('success', False))
        self._ever = self._ever or self._last
        if self._after_takeover: self._ever_after_takeover = self._ever_after_takeover or self._last
        return self._last if self._diagnostic else None

    def result(self):
        return {'success_ever': self._ever, 'success_final': self._last, 'success_after_takeover': self._ever_after_takeover if self._after_takeover else None}


class EpisodeBackend:
    """Horizon and private scorer. Do not expose this object to the planner."""
    def __init__(self, env, convert_action, client, obs, task, seed, horizon, arm):
        if arm != "H":
            raise ValueError(arm)
        self.env, self.convert_action, self.client = env, convert_action, client
        self.task, self.seed, self.horizon, self.arm = task, int(seed), int(horizon), arm
        self.task_instruction = str(obs["annotation.human.task_description"]) if "annotation.human.task_description" in obs else None
        self.steps = 0
        self.ended = False
        self.end_reason = None
        self._scorer = _PrivateScorer(False)
        self._native_started = False
        self.contact_queries = 0
        self.vla_gripper_counts = {"open": 0, "close": 0}
        self.gripper = 0.0
        self.guide_mode=os.environ.get('GUIDE_MODE')
        self.guide=None;self.last_guide=None;self.agent1=None
        if self.guide_mode:
            if self.guide_mode not in ('G1','G2'):raise ValueError('unsupported GUIDE mode')
            import sys
            from pathlib import Path
            sys.path.insert(0,str(Path(__file__).resolve().parent/'guide'))
            from stereo_objmem import StereoObjectMemory
            self.guide=StereoObjectMemory(task)
        self.obs = allowed_observation(obs)
        self.images = {key: collections.deque(maxlen=7) for key in CAMERAS.values()}
        self.states = collections.deque(maxlen=7)
        self._record_obs()
        self.client.begin_episode()
        self.client.task_fingerprint = hashlib.sha256(f"rcharness-contact-v1:{task}".encode()).hexdigest()

    def _record_obs(self):
        for key in self.images:
            self.images[key].append(self.obs[key])
        from entry import observation_to_state
        self.states.append(observation_to_state(self.obs))

    def step(self, action):
        if self.ended or self.steps >= self.horizon:
            raise EpisodeEnd()
        a = np.asarray(action, dtype=np.float32)
        if a.shape != (12,) or not np.isfinite(a).all():
            raise ValueError("action must be a finite 12-vector")
        try:
            obs, _reward, done, truncated, info = self.env.step(self.convert_action(a))
        except Exception as exc:
            raise EnvironmentInfrastructureFailure('environment step failed') from exc
        self.steps += 1
        self.obs = allowed_observation(obs)
        self._record_obs()
        self.gripper = float(a[6] >= .5)
        evaluator_success = bool(info.get("success", False))
        self._scorer.observe(info)
        # No success or reward is communicated to H, even indirectly through
        # stop conditions. Unexpected early Gym termination is an error.
        if evaluator_success:
            self.ended, self.end_reason = True, "evaluator_termination"
            raise EpisodeEnd()
        if done or truncated:
            self.ended, self.end_reason = True, "evaluator_termination"
            raise EpisodeEnd()
        if self.steps >= self.horizon:
            self.ended, self.end_reason = True, "horizon"
            raise EpisodeEnd()

    def vla_chunk(self, prompt, steps=16, noise_seed=None, num_candidates=1, scorer=None, selection_callback=None):
        if type(steps) is not int or not 1 <= steps <= 16:
            raise ValueError("steps must be 1..16")
        step = self.steps
        frame_indices = tuple(max(0, step-(3-i)*2) for i in range(4))
        from v05_sampling import candidate_seeds,select
        base_seed=self.seed * 1_000_003 + step if noise_seed is None else int(noise_seed)
        seeds=candidate_seeds(base_seed,num_candidates);started=time.monotonic();chunks=[]
        guide_context=None
        feedback_agent=getattr(getattr(self, 'agent1', None), 'policy_feedback', False)
        if feedback_agent and (num_candidates != 1 or self.guide is not None):
            raise ValueError('policy feedback requires one candidate and no other guide')
        if feedback_agent and getattr(getattr(self.client, 'inner', self.client), 'runtime_memory_enabled', False):
            raise ValueError('stateful XR1 memory is not supported for paired resampling')
        if getattr(self, 'agent1', None) is not None and not feedback_agent:
            guide_context=self.agent1.decision(self.obs,step,self.gripper)
        if getattr(self, 'guide', None):
            entry=self.guide.update(self.obs,step)
            if os.environ.get('GUIDE_FORCE_NO_CONDITION')=='1':entry=None
            # DEV-calibrated score threshold; confidence is a detector score,
            # not a probability of target correctness. Low-confidence candidate
            # coordinates get only the coarse G2 waypoint, not G1 gradients.
            requested_mode=self.guide_mode
            mode=requested_mode  # Each arm is evaluated independently.
            guide_context={'mode':mode,'requested_mode':requested_mode,'entry':entry,'c0':.1,'strength':20. if mode=='G1' else 1.0}
            guide_context['distance_schedule']=os.environ.get('GUIDE_DISTANCE_SCHEDULE','0')=='1'
        for candidate in seeds:
            options={} if guide_context is None else {'guide_context':guide_context}
            chunk=self.client.infer(
                _history(self.states), {key: _history(q) for key, q in self.images.items()}, prompt,
                action_noise_seed=candidate, action_chunk_length=16,
                memory_episode_id=f"{self.task}:seed{self.seed}", memory_control_step=step,
                memory_reset=not self._native_started, memory_history_frames=0,
                video_frame_indices=frame_indices,**options,
            )
            if guide_context is not None:self.last_guide={'step':step,'entry':guide_context['entry'],'metadata':self.client.inner.client.last_metadata}
            if np.asarray(chunk).shape != (16, 12) or not np.isfinite(chunk).all():raise ValueError("XR1 returned an invalid action chunk")
            chunks.append(chunk)
        if feedback_agent:
            candidate_chunk=np.array(chunks[0],copy=True)
            candidate_latency=time.monotonic()-started
            guide_context=self.agent1.decision(allowed_observation(self.obs),step,self.gripper,candidate_chunk,seeds[0])
            resample_calls=0;diagnostic=None;original_candidate=np.array(candidate_chunk,copy=True);original_seed=int(seeds[0])
            if isinstance(guide_context,dict) and guide_context.get("kind")=="agent_waypoints":
                from xr1_candidate_resample import geometry,rank,compatible
                target=guide_context["proposal"]["waypoints"][-1]
                start=allowed_observation(self.obs)[STATE_KEYS[0]]
                prefix=min(steps,4)
                first=geometry(candidate_chunk,start,target,prefix=prefix)
                diagnostic={"step":step,"source":"agent_final_waypoint","trigger":first,"initial_agent_reviewed_original_only":True,"candidates":[]}
                candidates=[candidate_chunk];rerank_seeds=[int(seeds[0])]
                if first["rerank_needed"]:
                    from xr1_candidate_resample import capture_inputs
                    diagnostic["input_capture"]=capture_inputs(self.agent1.directory/"candidate_resampling_inputs",step,_history(self.states),{key:_history(q) for key,q in self.images.items()},prompt,frame_indices,int(seeds[0]))
                    for alternate_seed in candidate_seeds(int(seeds[0]),3)[1:]:
                        alternate=self.client.infer(
                            _history(self.states),{key:_history(q) for key,q in self.images.items()},prompt,
                            action_noise_seed=alternate_seed,action_chunk_length=16,
                            memory_episode_id=f"{self.task}:seed{self.seed}",memory_control_step=step,
                            memory_reset=not self._native_started,memory_history_frames=0,
                            video_frame_indices=frame_indices)
                        alternate=np.asarray(alternate,dtype=float)
                        if alternate.shape!=(16,12) or not np.isfinite(alternate).all():raise ValueError("invalid resampled candidate")
                        candidates.append(alternate);rerank_seeds.append(alternate_seed);resample_calls+=1
                _,measures=rank(candidates,start,target,waypoints=guide_context["proposal"]["waypoints"],prefix=prefix)
                compatibility=[compatible(candidates[0],action,prefix=prefix) for action in candidates]
                eligible=[i for i,x in enumerate(compatibility) if x["compatible"]]
                if not eligible or 0 not in eligible:raise ValueError("invalid original candidate")
                winner=min(eligible,key=lambda i:measures[i]["nominal_waypoint_cost"])
                import json
                for seed_value,action,measurement,check in zip(rerank_seeds,candidates,measures,compatibility):
                    diagnostic["candidates"].append({"seed":seed_value,"action":action.tolist(),"nominal":measurement,"compatibility":check})
                diagnostic["chosen_index"]=winner;diagnostic["chosen_seed"]=rerank_seeds[winner]
                if winner:
                    from xr1_resample_review import review as review_alternative
                    review_result=review_alternative(getattr(self.agent1,"planner",None),allowed_observation(self.obs),CAMERAS,prompt,start,candidates[0],candidates[winner],guide_context["proposal"]["waypoints"],rerank_seeds[winner])
                    diagnostic["agent_review"]=review_result
                    if not review_result["accepted"]:winner=0
                diagnostic["approved_index"]=winner
                candidate_chunk=np.array(candidates[winner],copy=True);chunks[0]=candidate_chunk;seeds[0]=rerank_seeds[winner]
            metadata={"guide":{"active":False,"reason":"agent_no_guidance"}}
            if guide_context is not None:
                from xr1_execution_horizon import request
                guide_context=request(guide_context,steps)
                chunk=self.client.infer(
                    _history(self.states), {key:_history(q) for key,q in self.images.items()}, prompt,
                    action_noise_seed=seeds[0], action_chunk_length=16,
                    memory_episode_id=f"{self.task}:seed{self.seed}", memory_control_step=step,
                    memory_reset=not self._native_started, memory_history_frames=0,
                    video_frame_indices=frame_indices, guide_context=guide_context)
                if np.asarray(chunk).shape != (16,12) or not np.isfinite(chunk).all(): raise ValueError('invalid guided action chunk')
                metadata=self.client.inner.client.last_metadata or {}
                from xr1_path_safety import admit_guidance
                safety=admit_guidance(guide_context,metadata)
                metadata=dict(metadata);metadata['guide']=dict(metadata.get('guide') or {},path_safety=safety)
                if not safety['admitted']:
                    # Neither displacement limits nor a visual model review certify
                    # reachability or scene clearance. Preserve the frozen candidate.
                    metadata=dict(metadata);metadata['guide']=dict(metadata.get('guide') or {},active=False,reason=safety['reason'],path_safety=safety)
                    chunk=candidate_chunk
                from xr1_approach_only import selected_clear
                approach_gate=getattr(self.agent1,'last_approach_gate',{})
                selected_reject_reason='approach_only_selected_path_enters_standoff'
                if guide_context.get('kind')=='relative_candidate_edit':
                    relative_action=np.asarray(chunk);native_action=np.asarray(original_candidate)
                    active=bool((metadata.get('guide') or {}).get('active'))
                    constraints=(guide_context.get('execution_horizon')==16 and (metadata.get('guide') or {}).get('execution_horizon')==16 and
                                 np.array_equal(relative_action[0],native_action[0]) and
                                 np.array_equal(relative_action[:,3:],native_action[:,3:]) and
                                 float(np.max(np.abs(relative_action-native_action)))<=.100001)
                    if not active:
                        chunk=original_candidate;clear=True  # Preserve the actual sampler/off reason and exact native fallback.
                    else:
                        clear=constraints and self.agent1.approach_only.selected_clear(relative_action,self.obs[STATE_KEYS[0]],self.obs[STATE_KEYS[3]],self.obs[STATE_KEYS[4]])
                        if not constraints:selected_reject_reason='relative_selected_action_constraint_failure'
                else:clear=selected_clear(chunk,allowed_observation(self.obs)[STATE_KEYS[0]],approach_gate)
                if not clear:
                    metadata=dict(metadata);metadata['guide']=dict(metadata.get('guide') or {},active=False,reason=selected_reject_reason)
                    chunk=original_candidate
                chunks[0]=chunk
                self.last_guide={'step':step,'entry':guide_context['entry'],'metadata':metadata}
            if diagnostic is not None:
                active=bool((metadata.get("guide") or {}).get("active"))
                if not active and int(seeds[0])!=original_seed:
                    candidate_chunk=original_candidate;chunks[0]=original_candidate;seeds[0]=original_seed
                    diagnostic["rerank_reverted_reason"]="guidance_inactive"
                diagnostic["executed_candidate_seed"]=int(seeds[0]);diagnostic["guidance_active"]=active
                with (self.agent1.directory/"candidate_resampling.jsonl").open("a") as f:f.write(json.dumps(diagnostic,allow_nan=False)+"\n")
            self.agent1.feedback.begin(step=step,candidate_seed=seeds[0],candidate=candidate_chunk.tolist(),
                decision=self.agent1.last_decision,executed=np.asarray(chunks[0]).tolist(),guide=metadata.get('guide',{}))
            before_obs=feedback_state_snapshot(self.obs)
        chosen,detail=select(chunks,scorer);chunk=chunks[chosen]
        self.last_chunk_selection={'seeds':seeds,'chosen_index':chosen,'latency_s':time.monotonic()-started,**detail}
        if selection_callback is not None:selection_callback(dict(self.last_chunk_selection))
        self._native_started = True
        self.contact_queries += len(chunks) + int(feedback_agent and guide_context is not None) + (resample_calls if feedback_agent else 0)
        if np.asarray(chunk).shape != (16, 12) or not np.isfinite(chunk).all():
            raise ValueError("XR1 returned an invalid action chunk")
        inference_decision_s=time.monotonic()-started
        before_guidance_wrist=None
        if feedback_agent:
            from xr1_visual_intervention_feedback import eligible,encode
            if eligible(self.agent1.use_feedback,chosen,metadata.get('guide',{})):
                before_guidance_wrist=encode(self.obs[CAMERAS['wrist']])
        execute_steps=steps
        if feedback_agent:
            from xr1_execution_horizon import executed_steps
            execute_steps=executed_steps(guide_context,metadata,steps)
        execution_guard=None;execution_chunk=chunk;execution_issued=0;execution_receipts=[]
        if (feedback_agent and isinstance(guide_context,dict) and guide_context.get('kind')=='relative_candidate_edit'
                and bool((metadata.get('guide') or {}).get('active'))):
            from xr1_relative_execution_guard import RelativeExecutionGuard
            execution_guard=RelativeExecutionGuard(guide_context,self.obs,self.agent1.approach_only)
            execution_chunk=np.array(chunk,copy=True)
        try:
          for action_index in range(execute_steps):
            action=execution_chunk[action_index]
            if execution_guard is not None:
                action=execution_guard.choose(self.obs,action,original_candidate[action_index],action_index,self.steps,
                    closed=bool(self.gripper),holding=bool(self.agent1.grasp_confirmed))
                try:
                    current_ee,current_base,current_rotation=execution_guard.pose(self.obs)
                    execution_guard.events[-1]['public_pose']={'ee_base_m':current_ee.tolist(),
                        'base_world_m':current_base.tolist(),'base_quat_xyzw':current_rotation.as_quat().tolist()}
                except (KeyError,ValueError,TypeError):
                    execution_guard.events[-1]['public_pose']=None
                if execution_guard.handoff is not None:
                    execution_chunk[action_index:]=original_candidate[action_index:]
                    action=execution_chunk[action_index]
            if getattr(self, 'agent1', None) is not None:
                if action[6]>=.5:
                    self.agent1.approach_only.stopped=self.agent1.approach_only.stopped or 'executed_closure_command'
                self.agent1.last_actions.append(np.asarray(action,dtype=float).tolist())
                with (self.agent1.directory/'actions.jsonl').open('a') as f:
                    import json
                    action_record={'step':self.steps,'action':np.asarray(action,dtype=float).tolist()}
                    if execution_guard is not None:
                        action_record.update(execution_profile='relative_public_stepwise_handoff_v1',chunk_action_index=action_index,
                            source=execution_guard.events[-1]['source'],differs_from_native=execution_guard.events[-1]['differs_from_native'])
                    f.write(json.dumps(action_record)+'\n')
            before_step=self.steps;execution_issued+=1
            try:
                self.step(action)
            finally:
                if execution_guard is not None:
                    execution_receipts.append({'action_index':action_index,'before_step':before_step,'after_step':self.steps,
                        'issued_action_sha256':hashlib.sha256(np.ascontiguousarray(action,dtype=np.float32).tobytes()).hexdigest(),
                        'consumed_by_step_counter':self.steps>before_step})
            # Match the released gym wrapper: gripper_close >= .5 commands close.
            self.vla_gripper_counts["close" if action[6] >= .5 else "open"] += 1
        finally:
            if feedback_agent and self.steps>step:
                import json
                if execution_guard is not None:
                    actual_plan,actual_guide=execution_guard.qualify(original_candidate,execution_chunk,self.steps-step,
                        before_obs[STATE_KEYS[0]],metadata.get('guide') or {},issued_count=execution_issued)
                    actual_guide['execution_receipts']=execution_receipts
                    self.agent1.feedback.replace_execution(actual_plan.tolist(),actual_guide)
                    if self.last_guide is not None and self.last_guide.get('step')==step:
                        self.last_guide['metadata']=dict(metadata,guide=actual_guide)
                # self.obs is already a policy-visible copy from the last step;
                # the record below consumes it synchronously and never mutates it.
                after=self.obs
                if before_guidance_wrist is not None:
                    try:
                        self.agent1.visual_intervention_feedback={'before':before_guidance_wrist,'after':encode(after[CAMERAS['wrist']]),'from_step':step,'to_step':self.steps}
                    except (KeyError,ValueError,TypeError,OSError):
                        self.agent1.visual_intervention_feedback=None
                obs_summary={'ee_base_before':before_obs[STATE_KEYS[0]].tolist(),'ee_base_after':after[STATE_KEYS[0]].tolist(),
                    'base_before':before_obs[STATE_KEYS[3]].tolist(),'base_after':after[STATE_KEYS[3]].tolist(),
                    'base_quat_before':before_obs[STATE_KEYS[4]].tolist(),'base_quat_after':after[STATE_KEYS[4]].tolist(),
                    'gripper_before':before_obs[STATE_KEYS[2]].tolist(),'gripper_after':after[STATE_KEYS[2]].tolist(),
                    'image_sha256':{k:hashlib.sha256(after[v].tobytes()).hexdigest() for k,v in CAMERAS.items()},
                    'executed_steps':self.steps-step,'interpretation':'observed changes only; object outcome unknown'}
                self.agent1.feedback.observe(step=self.steps,observation_reference=f'policy_observation@{self.steps}',consequence=json.dumps(obs_summary),confidence=1.0)
                record=(self.agent1.feedback.latest() if hasattr(self.agent1.feedback,'latest')
                        else self.agent1.feedback.snapshot()[-1])
                record.update(candidate_latency_s=candidate_latency,total_inference_decision_s=inference_decision_s,
                    action_space='decoded normalized 16x12; EE 0:3, base 7:10',frame='EE base-relative approximation; base commands normalized',
                    time_scale='one row per environment control step',policy_version='see episode provenance model and commit')
                with (self.agent1.directory/'blocks.jsonl').open('a') as f:f.write(json.dumps(record,allow_nan=False)+'\n')

    def finish(self, reason):
        self.ended, self.end_reason = True, reason

    def score_after_episode(self):
        if not self.ended:
            raise RuntimeError("score is only available after episode end")
        return {**self._scorer.result(), "steps": self.steps, "end_reason": self.end_reason,
                "contact_queries": self.contact_queries}


# Calibrated 256x256 stereo pair, MuJoCo camera coordinates: +x right,
# +y up, -z forward. Parent is mobilebase0_support, whose center site is the
# origin of the exposed base and EE-relative state. Source: CAM_CONFIGS DEFAULT.
STEREO = {
    "left": ([-.5, .35, 1.05], [.55623853, .29935253, -.37678665, -.6775092]),
    "right": ([-.5, -.35, 1.05], [.6775091886520386, .3767866790294647, -.2993525564670563, -.55623859167099]),
}


def _ray(camera, pixel, size=(256, 256)):
    xy = np.asarray(pixel, dtype=float)
    if xy.shape != (2,) or not np.isfinite(xy).all():
        raise ValueError("pixel must be finite [x,y]")
    width, height = size
    if not (0 <= xy[0] < width and 0 <= xy[1] < height):
        raise ValueError("pixel outside image")
    position, q = STEREO[camera]
    f = height / (2 * math.tan(math.radians(60) / 2))
    direction = np.array([(xy[0]-width/2)/f, -(xy[1]-height/2)/f, -1.0])
    direction = Rotation.from_quat([q[1], q[2], q[3], q[0]]).apply(direction)
    return np.asarray(position, dtype=float), direction / np.linalg.norm(direction)


def triangulate(pixel_left, pixel_right):
    p, a = _ray("left", pixel_left)
    q, b = _ray("right", pixel_right)
    angle = math.degrees(math.acos(float(np.clip(a @ b, -1, 1))))
    if angle < 2:
        raise ValueError("stereo rays nearly parallel")
    distance, _, rank, _ = np.linalg.lstsq(np.column_stack((a, -b)), q-p, rcond=None)
    if rank < 2 or np.any(distance <= 0):
        raise ValueError("stereo point behind a camera or degenerate")
    x, y = p + distance[0]*a, q + distance[1]*b
    gap = float(np.linalg.norm(x-y))
    if gap > .08:
        raise ValueError(f"stereo mismatch: ray separation {gap:.3f} m")
    return {"xyz_base": ((x+y)/2).tolist(), "ray_gap_m": gap, "ray_angle_deg": angle}


class Robo:
    """Only public robot operations are allowed in planner cells."""
    def __init__(self, backend, planner):
        self._b, self._planner = backend, planner
        self._requested_images = []
        self._stereo_failures = {}
        self._point_cache = {}
        self._point_conflicts = set()
        self._home = self._b.obs[STATE_KEYS[0]].copy()

    def state(self):
        o = self._b.obs
        return {"ee_xyz_base": o[STATE_KEYS[0]].tolist(), "ee_quat_xyzw_base": o[STATE_KEYS[1]].tolist(),
                "gripper_qpos": o[STATE_KEYS[2]].tolist(), "base_xyz": o[STATE_KEYS[3]].tolist(),
                "base_quat_xyzw": o[STATE_KEYS[4]].tolist(), "step": self._b.steps,
                "steps_remaining": self._b.horizon-self._b.steps}

    def obs(self):
        """One observation request queues all three current policy cameras."""
        result = self.show(("left", "right", "wrist"))
        return {"state": self.state(), **result}

    def show(self, cameras=("left", "right", "wrist")):
        if isinstance(cameras, str): cameras = [cameras]
        cameras = list(cameras)
        if not cameras or any(c not in CAMERAS for c in cameras):
            raise ValueError("cameras must be left, right or wrist")
        self._requested_images.extend((c, self._b.obs[CAMERAS[c]].copy()) for c in cameras)
        return {"images_requested": cameras, "step": self._b.steps}

    def point(self, camera, description, fresh=True):
        if camera not in CAMERAS or not isinstance(description, str) or not description.strip():
            raise ValueError("point requires a camera and nonempty visual description")
        if type(fresh) is not bool:
            raise ValueError("fresh must be a boolean")
        step = self._b.steps
        frame = self._b.obs[CAMERAS[camera]].copy()
        key = (step, camera, description, hashlib.sha256(frame.tobytes()).digest())
        if key in self._point_conflicts:
            raise ValueError("inconsistent target pixels on unchanged observation; use a new viewpoint before grounding")
        if not fresh and key in self._point_cache:
            return list(self._point_cache[key])
        point = self._planner.point(camera, description, frame)
        if self._b.steps != step or hashlib.sha256(self._b.obs[CAMERAS[camera]].tobytes()).digest() != key[3]:
            raise ValueError("observation changed during point request")
        # Only successful, valid coordinates are memoized; never cache absence or errors.
        xy = np.asarray(point, dtype=float)
        if xy.shape != (2,) or not np.isfinite(xy).all() or np.any(xy < 0) or np.any(xy >= 256):
            raise ValueError("grounder could not identify a valid pixel")
        prior = self._point_cache.get(key)
        if prior is not None and np.linalg.norm(xy - np.asarray(prior)) > 16.0:
            self._point_conflicts.add(key)
            raise ValueError("inconsistent target pixels on unchanged observation; use a new viewpoint before grounding")
        if len(self._point_cache) >= 64:
            self._point_cache.clear()
            self._point_conflicts.clear()
        self._point_cache[key] = tuple(xy.tolist())
        return list(self._point_cache[key])

    def ground_stereo_joint(self, description):
        """One multimodal correspondence request; result is advisory only."""
        from stereo_recovery_offline import assess
        if not isinstance(description, str) or not description.strip() or len(description) > 500:
            raise ValueError("nonempty visual description required")
        step = self._b.steps
        images = {c:self._b.obs[CAMERAS[c]].copy() for c in ("left","right")}
        capture_id = hashlib.sha256(str(step).encode() + b"\x00" + images["left"].tobytes() + images["right"].tobytes()).hexdigest()
        left,right = self._planner.point_pair(description,images["left"],images["right"])
        if (self._b.steps != step or
            any(not np.array_equal(self._b.obs[CAMERAS[c]], images[c]) for c in images)):
            return {"status":"stale_capture","motion_authorized":False}
        frames = {c:{"camera":c,"step":step,"capture_id":capture_id} for c in images}
        episode_remaining=max(0,self._planner.max_calls-self._planner.attempt_count)
        budget=self._planner.run_budget
        remaining=min(episode_remaining,budget.remaining()) if budget is not None else episode_remaining
        result=assess(left,right,remaining,frames["left"],frames["right"],step)
        # Only validated finite image coordinates are exposed in the trace.
        result.update(capture_id=capture_id,capture_step=step,grounding_mode="joint_two_view",
                      left_pixel=[float(x) for x in left] if result["left_valid"] else None,
                      right_pixel=[float(x) for x in right] if result["right_valid"] else None)
        return result

    def compare_object_positions(self, first, second):
        """Estimate planar separation from one unchanged stereo observation; never judge success."""
        if (not isinstance(first, str) or not isinstance(second, str) or not first.strip() or not second.strip()
                or len(first) > 500 or len(second) > 500 or first.strip().casefold() == second.strip().casefold()):
            raise ValueError("two distinct object descriptions are required")
        a = self.ground_stereo_joint(first)
        if a.get("status") != "geometric_candidate":
            return {"status": "unknown", "reason": "first object not reliably grounded", "first": a}
        b = self.ground_stereo_joint(second)
        if b.get("status") != "geometric_candidate" or a.get("capture_id") != b.get("capture_id"):
            return {"status": "unknown", "reason": "second object grounding uncertain or observation changed", "first": a, "second": b}
        try:
            pa = np.asarray(a["geometry"]["xyz_base"], dtype=float)
            pb = np.asarray(b["geometry"]["xyz_base"], dtype=float)
            pixels = [(np.asarray(a[c], dtype=float), np.asarray(b[c], dtype=float)) for c in ("left_pixel", "right_pixel")]
            if (pa.shape != (3,) or pb.shape != (3,) or not np.isfinite(pa).all() or not np.isfinite(pb).all()
                    or any(x.shape != (2,) or y.shape != (2,) or not np.isfinite(x).all() or not np.isfinite(y).all() for x, y in pixels)):
                raise ValueError("invalid geometry")
        except (KeyError, TypeError, ValueError):
            return {"status": "unknown", "reason": "invalid object geometry", "first": a, "second": b}
        # Small grounding jitter on the same object can exceed a few pixels.
        # Treat near-coincident surface points as ambiguous rather than as two objects.
        if all(float(np.linalg.norm(x-y)) < 8.0 for x, y in pixels):
            return {"status": "unknown", "reason": "both descriptions may refer to the same visible point", "first": a, "second": b}
        return {"status": "geometric_estimate", "planar_distance_m": float(np.linalg.norm(pa[:2]-pb[:2])),
                "first": a, "second": b, "capture_step": a.get("capture_step"),
                "note": "Approximate surface-point separation only; grounding can be wrong, object identity and task success are not established."}

    def recover_stereo(self, description, max_pairs=2):
        """Capture both current images together; no automatic movement."""
        from stereo_recovery_offline import assess
        from planner import PointUnavailable
        if not isinstance(description, str) or not description.strip() or len(description) > 500:
            raise ValueError("nonempty visual description required")
        if type(max_pairs) is not int or not 1 <= max_pairs <= 3:
            raise ValueError("max_pairs must be 1..3")
        history = []
        previous_frame = None
        first_step = self._b.steps
        first_images = {c: self._b.obs[CAMERAS[c]].copy() for c in ("left", "right")}
        first_capture = hashlib.sha256(str(first_step).encode() + b"\x00" + first_images["left"].tobytes() + first_images["right"].tobytes()).hexdigest()
        cache_key = (first_capture, " ".join(description.casefold().split()), max_pairs)
        if cache_key in self._stereo_failures:
            episode_remaining = max(0, self._planner.max_calls - self._planner.attempt_count)
            budget = self._planner.run_budget
            remaining = min(episode_remaining, budget.remaining()) if budget is not None else episode_remaining
            return {"status":"uncertain", "history":copy.deepcopy(self._stereo_failures[cache_key]),
                    "history_is_historical":True, "remaining_calls_estimate":remaining,
                    "budget_note":"Snapshot only; the live ledger controls each call.",
                    "motion_authorized":False, "cached_failure":True,
                    "advice":"Same images, description, and retry count already failed. Consider a new observation or a different strategy."}
        for _ in range(max_pairs):
            step = self._b.steps
            images = {c: self._b.obs[CAMERAS[c]].copy() for c in ("left", "right")}
            capture_id = hashlib.sha256(str(step).encode() + b"\x00" + images["left"].tobytes() + images["right"].tobytes()).hexdigest()
            relation = "same_frame_reground" if capture_id == previous_frame else ("first_capture" if previous_frame is None else "changed_capture")
            previous_frame = capture_id
            frames = {c: {"camera": c, "step": step, "capture_id": capture_id} for c in images}
            pixels = []
            for camera in ("left", "right"):
                if (self._b.steps != step or
                    any(not np.array_equal(self._b.obs[CAMERAS[c]], images[c]) for c in images)):
                    return {"status":"stale_capture", "history":history, "motion_authorized":False}
                budget = self._planner.run_budget
                if self._planner.attempt_count >= self._planner.max_calls or (budget is not None and not budget.available()):
                    return {"status":"budget_unavailable", "history":history, "motion_authorized":False}
                try:
                    pixels.append(self._planner.point(camera, description, images[camera]))
                except PointUnavailable:
                    pixels.append(None)
            if (self._b.steps != step or
                any(not np.array_equal(self._b.obs[CAMERAS[c]], images[c]) for c in images)):
                return {"status":"stale_capture", "history":history, "motion_authorized":False}
            episode_remaining = max(0, self._planner.max_calls - self._planner.attempt_count)
            budget = self._planner.run_budget
            remaining = min(episode_remaining, budget.remaining()) if budget is not None else episode_remaining
            result = assess(pixels[0], pixels[1], remaining, frames["left"], frames["right"], self._b.steps)
            result.update(capture_id=capture_id, capture_step=step, capture_relation=relation)
            history.append(result)
            if result["status"] == "geometric_candidate":
                return {"status":"geometric_candidate", "history":history, "motion_authorized":False}
        self._stereo_failures[cache_key] = copy.deepcopy(history)
        return {"status":"uncertain", "history":history, "motion_authorized":False, "cached_failure":False}

    def triangulate(self, pixel_left, pixel_right):
        return triangulate(pixel_left, pixel_right)

    def check(self, question, cameras=("left", "right", "wrist")):
        if isinstance(cameras, str): cameras = [cameras]
        if not cameras or any(c not in CAMERAS for c in cameras): raise ValueError("invalid cameras")
        return self._planner.check(str(question), [(c, self._b.obs[CAMERAS[c]].copy()) for c in cameras])

    def visual_check(self, question, cameras=("left", "right", "wrist")):
        """Observation-only three-state visual assessment; never task truth."""
        cameras=validate_visual_check(question,cameras)
        step=self._b.steps
        images=[(c,self._b.obs[CAMERAS[c]].copy()) for c in cameras]
        result=self._planner.check_tristate(question,images)
        if (self._b.steps != step or
            any(not np.array_equal(self._b.obs[CAMERAS[c]], image) for c,image in images)):
            return {"status":"unknown","reason":"observation changed during check","step":step}
        return {"status":result["status"],"reason":result["reason"],"step":step,
                "note":"visual estimate only; not environment success"}

    def _action(self):
        a = np.zeros(12, dtype=np.float32)
        a[6] = self._b.gripper
        return a

    def joint_approach(self, description, height):
        """Joint grounding and bounded approach; uncertain views cause no motion."""
        if isinstance(height, bool) or not isinstance(height, (int, float)) or not math.isfinite(height) or not .05 <= height <= .3:
            raise ValueError("pregrasp height must be between 0.05 and 0.30 m")
        grounding = self.ground_stereo_joint(description)
        if grounding.get("status") != "geometric_candidate":
            return {"reached": False, "reason": "target_not_localized", "grounding": grounding}
        confirmation = self.ground_stereo_joint(description)
        if (confirmation.get("status") != "geometric_candidate" or
                confirmation.get("capture_id") != grounding.get("capture_id")):
            return {"reached": False, "reason": "joint_confirmation_unavailable", "grounding": grounding, "confirmation": confirmation}
        separation = max(float(np.linalg.norm(np.asarray(grounding[c]) - np.asarray(confirmation[c])))
                         for c in ("left_pixel", "right_pixel"))
        if separation > 16.0:
            return {"reached": False, "reason": "joint_candidates_inconsistent", "pixel_separation": separation,
                    "grounding": grounding, "confirmation": confirmation}
        xyz = np.asarray(grounding["geometry"]["xyz_base"], dtype=float)
        target = xyz.copy()
        target[2] += height
        if np.linalg.norm(target - self._b.obs[STATE_KEYS[0]]) > 1.0:
            return {"reached": False, "reason": "approach_exceeds_motion_limit", "grounding": grounding, "confirmation": confirmation}
        result = self.move_ee_above(xyz.tolist(), height)
        return {**result, "grounding": grounding, "confirmation": confirmation, "note": "Agreement does not establish target identity or a grasp."}

    def move_ee_above(self, xyz, height):
        """Approach above a currently localized point, in the robot base frame."""
        point = np.asarray(xyz, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all(): raise ValueError("invalid grounded point")
        if isinstance(height, bool) or not isinstance(height, (int, float)) or not math.isfinite(height) or not .05 <= height <= .3:
            raise ValueError("pregrasp height must be between 0.05 and 0.30 m")
        target = point.copy(); target[2] += height
        return self.move_ee_to(target.tolist())

    def move_ee_to(self, xyz, orientation=None, max_steps=100, tolerance=.035):
        target = np.asarray(xyz, dtype=float)
        if target.shape != (3,) or not np.isfinite(target).all(): raise ValueError("invalid EE target")
        if np.linalg.norm(target-self._b.obs[STATE_KEYS[0]]) > 1.0: raise ValueError("EE move exceeds 1 m")
        if not 1 <= int(max_steps) <= 200 or not .005 <= float(tolerance) <= .1: raise ValueError("invalid budget/tolerance")
        desired = None if orientation is None else Rotation.from_rotvec(np.asarray(orientation, dtype=float))
        for _ in range(int(max_steps)):
            err = target-self._b.obs[STATE_KEYS[0]]
            rot = np.zeros(3) if desired is None else (desired * Rotation.from_quat(self._b.obs[STATE_KEYS[1]]).inv()).as_rotvec()
            if np.linalg.norm(err) <= tolerance and (desired is None or np.linalg.norm(rot) <= .15):
                return {"reached": True, "position_error_m": float(np.linalg.norm(err))}
            a = self._action()
            a[:3], a[3:6] = np.clip(err/.05, -.5, .5), np.clip(rot/.5, -.5, .5)
            self._b.step(a)
        return {"reached": False, "position_error_m": float(np.linalg.norm(target-self._b.obs[STATE_KEYS[0]]))}

    def move_base(self, dx, dy, dyaw=0., max_steps=120, tolerance=.06):
        delta = np.asarray([dx, dy, dyaw], dtype=float)
        if not np.isfinite(delta).all() or np.linalg.norm(delta[:2]) > 1.0 or abs(delta[2]) > math.pi:
            raise ValueError("base displacement exceeds bounded primitive")
        if not 1 <= int(max_steps) <= 240: raise ValueError("invalid step budget")
        o = self._b.obs
        yaw0 = Rotation.from_quat(o[STATE_KEYS[4]]).as_euler('xyz')[2]
        rot0 = np.array([[math.cos(yaw0), -math.sin(yaw0)], [math.sin(yaw0), math.cos(yaw0)]])
        goal = o[STATE_KEYS[3]][:2] + rot0 @ delta[:2]
        target_yaw = yaw0 + delta[2]
        for _ in range(int(max_steps)):
            o = self._b.obs
            yaw = Rotation.from_quat(o[STATE_KEYS[4]]).as_euler('xyz')[2]
            world = goal-o[STATE_KEYS[3]][:2]
            err_yaw = (target_yaw-yaw+math.pi) % (2*math.pi)-math.pi
            if np.linalg.norm(world) <= tolerance and abs(err_yaw) <= .08:
                return {"reached": True, "position_error_m": float(np.linalg.norm(world)), "yaw_error_rad": float(err_yaw)}
            rot = np.array([[math.cos(yaw), math.sin(yaw)], [-math.sin(yaw), math.cos(yaw)]])
            a = self._action(); a[7:9] = np.clip(rot @ world, -.4, .4); a[9] = np.clip(err_yaw, -.4, .4); a[11] = 1.
            self._b.step(a)
        return {"reached": False, "position_error_m": float(np.linalg.norm(goal-self._b.obs[STATE_KEYS[3]][:2]))}

    def navigate_to(self, description, stop_distance=.8, max_steps=120):
        left, right = self.point("left", description), self.point("right", description)
        xyz = np.array(self.triangulate(left, right)["xyz_base"])
        length = float(np.linalg.norm(xyz[:2]))
        if length < 1e-6: raise ValueError("navigation target too close")
        distance = np.clip(length-float(stop_distance), 0., 1.)
        step_before = self._b.steps
        result = self.move_base(*(xyz[:2]*distance/length), max_steps=max_steps)
        result["planned_translation_m"] = float(distance)
        result["steps_executed"] = self._b.steps - step_before
        result["within_stop_distance"] = bool(length <= stop_distance)
        result["visual_target_xyz_base"] = xyz.tolist()
        return result

    def navigate_to_joint(self, description, stop_distance=.8, max_steps=120):
        """Explicit navigation request using one joint visual grounding call."""
        if (isinstance(stop_distance, bool) or not isinstance(stop_distance, (int,float)) or
                not math.isfinite(stop_distance) or not .2 <= stop_distance <= 2.0):
            raise ValueError("stop distance must be 0.2..2 m")
        if type(max_steps) is not int or not 1 <= max_steps <= 120:
            raise ValueError("navigation max_steps must be 1..120")
        grounding=self.ground_stereo_joint(description)
        if grounding.get("status") != "geometric_candidate":
            return {"reached":False,"reason":"target_not_localized","grounding":grounding}
        xyz=np.asarray(grounding["geometry"]["xyz_base"],dtype=float)
        length=float(np.linalg.norm(xyz[:2]))
        if length < 1e-6:
            return {"reached":False,"reason":"target_too_close","grounding":grounding}
        distance=float(np.clip(length-stop_distance,0.,1.))
        step_before = self._b.steps
        result=self.move_base(*(xyz[:2]*distance/length),max_steps=max_steps)
        return {**result, "grounding":grounding, "planned_translation_m":distance,
                "steps_executed":self._b.steps-step_before,
                "within_stop_distance":bool(length <= stop_distance),
                "note":"Reached describes the navigation target; it does not imply a changed viewpoint and does not prove target identity."}

    def set_gripper(self, closed, max_steps=20):
        if not isinstance(closed, bool) or not 1 <= int(max_steps) <= 60: raise ValueError("invalid gripper command")
        self._b.gripper = float(closed)
        initial = self._b.obs[STATE_KEYS[2]].copy()
        previous, stable = initial.copy(), 0
        settled = False
        for index in range(int(max_steps)):
            self._b.step(self._action())
            current = self._b.obs[STATE_KEYS[2]].copy()
            stable = stable + 1 if np.linalg.norm(current-previous) < .0005 else 0
            previous = current
            if index >= 4 and stable >= 3:
                settled = True
                break
        final = self._b.obs[STATE_KEYS[2]].copy()
        return {"commanded_closed": closed, "settled": settled, "qpos_before": initial.tolist(),
                "qpos_after": final.tolist(), "note": "settled qpos is a proxy; it does not establish a grasp or full opening"}

    def release(self, max_steps=20): return self.set_gripper(False, max_steps=max_steps)
    def home(self, max_steps=100): return self.move_ee_to(self._home, max_steps=max_steps)

    def wait(self, steps):
        if type(steps) is not int or not 1 <= steps <= 200:
            raise ValueError("wait requires 1..200 steps")
        for _ in range(steps):
            self._b.step(self._action())
        return {"steps_executed": steps}

    def vla_act(self, prompt, max_chunks=4, stop="none", check_every=2):
        if not isinstance(prompt, str) or not prompt.strip() or not 1 <= int(max_chunks) <= 8:
            raise ValueError("contact prompt and 1..8 chunks required")
        if stop not in ("none", "gripper_stalled", "visual") or not 1 <= int(check_every) <= 8:
            raise ValueError("invalid observation-only stop")
        current_instruction = getattr(self._b, "task_instruction", None)
        exact_task = isinstance(current_instruction, str) and prompt == current_instruction
        if not exact_task and not any(word in prompt.lower() for word in ("grasp", "grip", "pick", "place", "move", "insert", "press", "pull", "push", "open", "close", "turn", "contact")):
            raise ValueError("XR1 requires the exact current task instruction or a contact-rich prompt")
        prior = self._b.obs[STATE_KEYS[2]].copy()
        guarded_visual = stop == "visual" and getattr(self._planner, "_card_replay", False)
        try:
            for index in range(int(max_chunks)):
                if stop == "visual":
                    guard = getattr(self._planner, "_check_card_headroom", None)
                    if guard is not None: guard()
                if guarded_visual and index % int(check_every) == 0 and index + int(check_every) <= int(max_chunks):
                    # Reserve the shared-ledger postcheck before moving so a
                    # concurrent worker cannot consume it during contact.
                    self._planner.reserve_postcheck()
                self._b.vla_chunk(prompt)
                if (index+1) % int(check_every): continue
                current = self._b.obs[STATE_KEYS[2]].copy()
                if stop == "gripper_stalled" and np.linalg.norm(current-prior) < .001:
                    return {"stopped": "gripper_stalled_proxy", "chunks": index+1}
                prior = current
                if stop == "visual" and self.check(f"Has this contact action completed? {prompt}")["yes"]:
                    return {"stopped": "visual_check", "chunks": index+1}
            return {"stopped": "chunk_budget", "chunks": int(max_chunks)}
        finally:
            if guarded_visual: self._planner.discard_postcheck()

    def contact_with_visual_check(self, prompt, question, max_chunks=1):
        """Reserve one postcheck before contact; no environment success access."""
        if not isinstance(question, str) or not question.strip() or len(question) > 500:
            raise ValueError("a bounded visual question is required")
        if type(max_chunks) is not int or not 1 <= max_chunks <= 2:
            raise ValueError("contact limited to one or two chunks")
        counts = getattr(self._b, "vla_gripper_counts", None)
        before = dict(counts) if counts is not None else None
        qpos_before = self._b.obs[STATE_KEYS[2]].copy() if counts is not None else None
        self._planner.reserve_postcheck()
        try:
            self.vla_act(prompt, max_chunks=max_chunks, stop="none")
            step = self._b.steps
            images = [(c, self._b.obs[CAMERAS[c]].copy()) for c in ("left", "right", "wrist")]
            result = self._planner.check_tristate(question, images)
            if self._b.steps != step:
                return {"status":"unknown", "reason":"observation changed during check"}
            feedback = {"status":result["status"], "reason":result["reason"], "step":step,
                        "note":"visual estimate only; not environment success"}
            if before is not None:
                feedback["gripper_commands"] = {k: counts[k] - before[k] for k in ("open", "close")}
                feedback["gripper_qpos_before"] = qpos_before.tolist()
                feedback["gripper_qpos_after"] = self._b.obs[STATE_KEYS[2]].tolist()
                feedback["gripper_feedback_note"] = "Commands and proprioception are not proof of a grasp or task success."
            return feedback
        finally:
            self._planner.discard_postcheck()

    def done(self):
        self._b.finish("planner_done")
        raise EpisodeEnd()
