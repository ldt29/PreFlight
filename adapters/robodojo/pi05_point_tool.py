"""G1 point consumer shared by public perception and isolated oracle diagnostics.

The planner remains a mandatory admission check. Its generated trajectory is
NOT the sampling objective. No privileged perception is implemented here.
"""
import hashlib
import copy
import json
import os
import types
from pathlib import Path
import numpy as np
from pi05_point_cost import bounded_approach_target
from pi05_point_target import target as cost_target, validate_profile


def point_target_profile(model):
    value = getattr(model, 'point_target_profile', os.environ.get('MG_G1_POINT_TARGET_PROFILE', 'semantic'))
    return validate_profile(value, point_axes(model))


def point_temporal(model):
    value = getattr(model, 'point_cost_temporal', os.environ.get('MG_G1_POINT_TEMPORAL', 'endpoint'))
    if value not in ('endpoint', 'prefix_mean'):
        raise ValueError('registered point-cost temporal support required')
    return value


def point_z_weight(model):
    value = float(getattr(model, 'point_cost_z_weight', os.environ.get('MG_G1_POINT_Z_WEIGHT', '1')))
    if value not in (1., .1):
        raise ValueError('registered vertical point-cost weight required')
    return value


def point_axes(model):
    """Host-registered cost axes; full 3D evidence and all guards stay required."""
    value = getattr(model, 'point_cost_axes', os.environ.get('MG_G1_POINT_AXES', 'xyz'))
    if value not in ('xyz', 'xy'):
        raise ValueError('registered world point-cost axes required')
    return value


def point_horizon(model):
    """Registered cost window; execution length and native checks stay separate."""
    value = getattr(model, 'point_cost_horizon', os.environ.get('MG_G1_COST_HORIZON', str(model.horizon)))
    if isinstance(value, str) and value in ('8', '16'):
        value = int(value)
    if type(value) is not int or value not in (8, 16) or value > model.horizon:
        raise ValueError('registered point cost window must fit executed prefix')
    return value


def calibration(path, digest, *, v14=False):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('point calibration content changed')
    result = json.loads(raw)
    strength = result.get('selected_fixed_strength')
    if (result.get('split') != 'DEV tuning numerical G1 point calibration' or
            result.get('cases') != 15 or result.get('range_profile') not in ('native_endpoint_2_10_30cm','public_initial_semantic_points_v1') or
            type(strength) not in (int, float) or strength not in (.01,.05,.1,.2,.5,1.,5.,20.,100.,1000.,10000.) or result.get('environment_actions') != 0):
        raise ValueError('completed registered point calibration required')
    if strength>100. and result['range_profile']!='public_initial_semantic_points_v1':
        raise ValueError('large coefficient requires actual public-target calibration')
    if v14 and result.get("mechanics")!="v14_clean_late_adaptive":
        raise ValueError("actual v1.4 schedule calibration required")
    expected = int(os.environ.get('MG_G1_COST_HORIZON', '16'))
    if expected not in (8, 16) or result.get('point_cost_horizon', 16) != expected:
        raise ValueError('point cost window differs from numerical calibration')
    expected_axes = point_axes(types.SimpleNamespace())
    if result.get('point_cost_axes', 'xyz') != expected_axes:
        raise ValueError('point cost axes differ from numerical calibration')
    if result.get('point_target_profile', 'semantic') != point_target_profile(types.SimpleNamespace()):
        raise ValueError('point target reference differs from numerical calibration')
    if result.get('point_cost_temporal','endpoint') != point_temporal(types.SimpleNamespace()):
        raise ValueError('point-cost temporal support differs from calibration')
    if result.get('point_cost_z_weight', 1.) != point_z_weight(types.SimpleNamespace()):
        raise ValueError('vertical point-cost weight differs from calibration')
    native_profile = result.get('native_autotune_profile')
    active_cache = os.environ.get('MG_NATIVE_AUTOTUNE_CACHE_SHA256')
    if (bool(os.environ.get('MG_NATIVE_AUTOTUNE_CACHE_PATH')) != bool(active_cache)
            or active_cache != (native_profile or {}).get('cache_sha256')
            or (native_profile is not None and native_profile.get('strict_complete_aot') is not True)):
        raise ValueError('native numerical cache profile differs from calibration')
    return float(strength)


def sampler(model, arm, comparison=False):
    import jax.numpy as jnp
    from openpi.shared import nnx_utils
    from pi05_point_cost import make_point_flow_cost
    from pi05_x5_fk import link6_in_base
    from pi05_guided_sampler import sample_actions_guided
    if not hasattr(model, '_point_samplers'):
        model._point_samplers = {}
    cost_window = model.horizon if comparison else point_horizon(model)
    axes = 'xyz' if comparison else point_axes(model)
    z_weight=point_z_weight(model)
    temporal=point_temporal(model)
    if temporal!='endpoint' and (comparison or axes!='xyz' or point_target_profile(model)!='semantic'):
        raise ValueError('prefix point cost requires original semanticXYZ reference')
    if z_weight!=1. and (comparison or axes!='xyz' or point_target_profile(model)!='semantic'):
        raise ValueError('weighted point requires original semanticXYZ reference')
    key=(arm,comparison,bool(getattr(model,'v14_enabled',False)),cost_window,axes,z_weight,temporal)
    if key not in model._point_samplers:
        def method(policy_model, rng, observation, noise, strength, state, base, point):
            cost = None if comparison else make_point_flow_cost(arm=arm, horizon=cost_window, state=state,
                q01=model.lo, q99=model.hi, base=base, tcp_offset=model.jaw_offset,
                target_world_m=point, fk=link6_in_base, chain=model.chain, axes=axes, z_weight=z_weight, temporal=temporal)
            if getattr(model,'v14_enabled',False):
                from pi05_v14_sampler import sample_actions_v14
                from pi05_v14_cost import make_path_cost
                import jax
                if comparison:
                    cost=make_path_cost(arm=arm,horizon=model.horizon,state=state,q01=model.lo,q99=model.hi,
                        base=base,tcp_offset=model.jaw_offset,reference_world_m=point,fk=link6_in_base,chain=model.chain)
                return jax.lax.cond(strength==0,
                    lambda _: (sample_actions_guided(policy_model,rng,observation,noise=noise),jnp.zeros((10,8))),
                    lambda _: sample_actions_v14(policy_model,rng,observation,noise=noise,guidance_strength=strength,guidance_cost=cost,max_grad_norm=1.),None)
            return sample_actions_guided(policy_model, rng, observation, noise=noise,
                guidance_strength=strength, guidance_cost=cost, max_grad_norm=1.)
        model._point_samplers[key] = nnx_utils.module_jit(types.MethodType(method, model.policy._model))
    return model._point_samplers[key]


def execute(model, *, raw, cal, state, observation, noise, rng, candidate,
            physical, decision, keypoint_world_m, pixel_xy, evidence, review=None):
    import jax.numpy as jnp
    from pi05_compare_fk import pose_matrix
    from pi05_native_output import decode_policy_actions
    from pi05_action_guard import select_action
    from pi05_agent_tcp_action import target as action_target
    from agp_planner_client import request_plan
    from agp_trajectory_cost import validate_reference
    from agp_flow_adapter import merge_selected_arm
    from agp_execution_gate import assess
    c = physical[:model.horizon].copy()
    d = dict(decision)
    report = dict(evidence, decision=copy.deepcopy(review if review is not None else {'status': 'ok', 'output': decision}),
                  guidance_tool=('G1_squared_executed_prefix_point_mean' if point_temporal(model)=='prefix_mean' else 'G1_squared_executed_endpoint_point'),
                  target_part_hypothesis=d.get('target_part'),
                  execution_surface_pixel_xy=np.asarray(pixel_xy, float).tolist())
    report['point_cost_z_weight'] = point_z_weight(model)
    report['point_cost_temporal'] = point_temporal(model)
    report['point_cost_support_indices'] = list(range(point_horizon(model))) if point_temporal(model)=='prefix_mean' else [point_horizon(model)-1]
    report['point_cost_window'] = {'start_index': 0, 'end_index': point_horizon(model)-1,
        'executed_prefix': model.horizon, 'point_cost_axes': point_axes(model),
        'cost': 'world'+point_axes(model).upper()+' squared distance at window end',
        'verification': 'unchanged complete executed-prefix endpoint and all native checks'}
    def fallback(reason, **extra):
        if getattr(model,'v14_enabled',False):model.v14_budget.release()
        return c.copy(), dict(report, admission=reason, **extra)
    point = np.asarray(keypoint_world_m, float)
    if point.shape != (3,) or not np.isfinite(point).all():
        return fallback('point_nonfinite')
    if not isinstance(d.get('target_part'), str) or not d['target_part'].strip():
        return fallback('point_part_evidence_unavailable')
    if (not model.rgbd_enabled or not model.approach_only or not model.execution_enabled or
            d.get('phase') != 'approach' or d.get('intervene') is not True or
            d.get('arm') not in ('left', 'right') or model.grasp_gate.confirmed or
            np.min(state[[6, 13]]) < .9):
        return fallback('point_approach_scope_unavailable')
    v14=bool(getattr(model,'v14_enabled',False));reference_path=None
    if v14:
        from pi05_v14_runtime import comparison as compare
        report.update(target_mode_requested='comparison' if model.comparison_enabled and model.mode!='observation_guidance' else 'absolute',
            target_mode_applied='no_edit',comparison_gate_ref=model.v14_gate_sha)
        if not model.v14_budget.reserve():return fallback('v14_verification_budget_unavailable')
        if model.comparison_enabled and model.mode!='observation_guidance':
            try:
                compare_fn=model._oracle_comparison if getattr(model,'oracle_comparison_diagnostic',False) else lambda **kw:compare(model,**kw)
                reference_path,record=compare_fn(observation=observation,noise=noise,rng=rng,candidate=candidate,physical=physical,cal=cal)
            except Exception as exc:
                model.v14_budget.release();return fallback('v14_K4_unavailable',error=type(exc).__name__)
            report['comparison']=record
            if reference_path is None or record.get('arm')!=d['arm']:
                model.v14_budget.release();return fallback(record['reason'] if reference_path is None else 'comparison_arm_evidence_contradiction')
    arm = d['arm']; side = 0 if arm == 'left' else 1; start = side*7
    roots = {a: np.asarray(pose_matrix(cal[a+'_root_world_wxyz']), float) for a in ('left', 'right')}
    before = model._native_tcp_paths(c, cal)[:, side]
    current = model._native_tcp_paths(np.asarray(state)[None, :], cal)[0, side]
    condition = bounded_approach_target(current, point,
        stand_off_m=model.execution_stand_off_m,
        tracking_margin_m=model.execution_tracking_margin_m)
    report['point_condition'] = condition
    if condition['status'] != 'bounded_approach':
        return fallback('point_native_contact_handoff')
    if v14:
        latch=model.v14_latch.update(key=str(evidence.get('target_role') or getattr(model,'identity_role',None) or getattr(model,'object_role','source'))+'/'+arm,
            observation_ref=model._current_rgbd()[1]['observation_ref'],phase=d['phase'],distance=float(np.linalg.norm(point-current)),
            initialize=os.environ.get('MG_V14_INITIAL_APPROACH')=='1' and model.chunk==0)
        report['stage_hysteresis']=latch
        if not latch['active']:return fallback('v14_approach_hysteresis_pending')
        planner_timeout=model.v14_budget.tool('static_assumed_empty_planner')
    planner_goal = np.asarray(condition['effective_target_world_m'], float)
    delta = roots[arm][:3, :3].T @ (planner_goal-current)
    start_base=(np.linalg.inv(roots[arm])@np.r_[current, 1.])[:3]
    planner_action = action_target(delta.tolist(), start_base, roots[arm])
    # The semantic point remains authoritative. The optional calibrated HOW
    # profile changes only the cost reference Z to the native executed anchor;
    # it is not the bounded planner waypoint or an agent-authored translation.
    goal=point.copy()
    sampling_goal=cost_target(point,before,point_horizon(model)-1,
        profile=point_target_profile(model),axes=point_axes(model))
    full_delta=roots[arm][:3,:3].T@(goal-current)
    report['planner_approach_action']=planner_action
    report['point_condition']={'original_keypoint_world_m':point.tolist(),
        'effective_target_world_m':goal.tolist(),'keypoint_distance_from_current_tcp_m':float(np.linalg.norm(goal-current)),
        'sampler_target_world_m':sampling_goal.tolist(),'point_target_profile':point_target_profile(model),
        'sampler_target_scope':'Registered HOW reference; full measured semantic XYZ remains the original keypoint and verifier target.',
        'planner_approach_condition':condition,
        'scope':'Absolute point-cost condition; not a requested Cartesian command. Separate planner delta is bounded.'}
    # This adapter-derived delta is only the existing planner's input format.
    # It is not a second, model-authored target or a tracking-cost objective.
    d['tcp_delta_base_m'] = delta.tolist()
    report['agent_tcp_action']={'tcp_start_base_m':start_base.tolist(),
        'tcp_delta_base_m':full_delta.tolist(),'tcp_goal_world_m':goal.tolist(),
        'delta_norm_m':float(np.linalg.norm(full_delta)), 'source':'absolute_keypoint_geometry_record',
        'scope':'Legacy geometry-record decomposition of absolute G1 point, NOT an agent-authored or executed translation. Bounded planner request is separate.'}
    native_distance = float(np.linalg.norm(before[-1]-point))
    if native_distance <= model.execution_stand_off_m+model.execution_tracking_margin_m:
        return fallback('point_candidate_reaches_contact_boundary')
    obs_id = hashlib.sha256(np.ascontiguousarray(raw['vision']['cam_head']['color']).tobytes()+
                            np.ascontiguousarray(state).tobytes()).hexdigest()
    state_source = model.raw['state']
    # Bind the public raw robot-state content too; do not merely rehash the
    # captured state if a different observation arrives while planning.
    state_digest = hashlib.sha256(json.dumps({k: np.asarray(v).tolist() for k,v in state_source.items()},
        sort_keys=True, allow_nan=False).encode()).hexdigest()
    def current_id():
        now = hashlib.sha256(json.dumps({k: np.asarray(v).tolist() for k,v in model.raw['state'].items()},
            sort_keys=True, allow_nan=False).encode()).hexdigest()
        if now != state_digest:
            return 'public_robot_state_changed'
        return hashlib.sha256(np.ascontiguousarray(model.raw['vision']['cam_head']['color']).tobytes()+
                              np.ascontiguousarray(state).tobytes()).hexdigest()
    try:
        guide = request_plan({'observation_id': obs_id, 'state': state.tolist(),
            'bases': {a: roots[a].tolist() for a in roots}, 'decision': d,
            'fingers_m': {'left': .044, 'right': .044}, 'held': {'left': False, 'right': False},
            'evidence': {a: 'unverified empty-gripper simulation assumption' for a in roots},
            'horizon': model.horizon, 'policy_dt': .04}, port=int(os.environ['MG_AGP_SERVICE_PORT']),
            timeout=planner_timeout if v14 else 180., current_observation_id=current_id)
        reference = validate_reference(guide, arm, model.horizon, .04)
        strength = model.comparison_strength if reference_path is not None else model.point_strength
        sample = sampler(model, arm, True) if reference_path is not None else sampler(model, arm)
        args = (rng, observation, noise)
        geometry = (jnp.asarray(state), jnp.asarray(roots[arm]), jnp.asarray(reference_path if reference_path is not None else sampling_goal))
        zero = sample(*args, jnp.asarray(0.), *geometry)
        if v14:zero,zero_trace=zero
        zero.block_until_ready()
        zero_physical = decode_policy_actions(model.policy, zero, observation.state)
        def exact(a, b):
            a, b = np.asarray(a), np.asarray(b)
            return a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes()
        zero_exact = exact(candidate, zero) and exact(physical, zero_physical)
        guided = sample(*args, jnp.asarray(strength), *geometry)
        if v14:
            guided,step_trace=guided
            report['native_sampler_mode']='v14_clean_late_adaptive'
        guided.block_until_ready()
        if v14 and (not np.isfinite(np.asarray(step_trace)).all() or not np.all(np.asarray(step_trace)[:,7]==1)):
            invalid=model.out/('v14_invalid_trace_%04d.npz'%model.chunk)
            with invalid.open('xb') as stream:np.savez_compressed(stream,step_trace=np.asarray(step_trace))
            return fallback('v14_guidance_trace_invalid',invalid_trace_ref={'path':str(invalid),'sha256':hashlib.sha256(invalid.read_bytes()).hexdigest()})
        projected = merge_selected_arm(candidate, guided, arm=arm, horizon=model.horizon)
        proposal = decode_policy_actions(model.policy, projected, observation.state)[:model.horizon]
        if v14:
            from pi05_v14_bounds import bound
            proposal,final_bounds=bound(c,proposal,arm=arm,paths=lambda x:model._native_tcp_paths(x,cal))
            if evidence.get('candidate_feasibility',{}).get('reason')=='unique_near_public_candidate_only':
                from pi05_vertical_projection_dev import project as project_vertical
                proposal,projection=project_vertical(c,proposal,arm=arm,target=point,paths=lambda x:model._native_tcp_paths(x,cal))
                proposal,projected_bounds=bound(c,proposal,arm=arm,paths=lambda x:model._native_tcp_paths(x,cal))
                from pi05_prefix_refinement_dev import refine as refine_prefix
                proposal,refinement=refine_prefix(c,proposal,arm=arm,target=point,paths=lambda x:model._native_tcp_paths(x,cal))
                report['candidate_feasibility_refinement']=refinement
                report['candidate_feasibility_projection']=projection
                report['candidate_feasibility_projected_bounds']=projected_bounds
            else:
                from pi05_endpoint_refinement import refine_failed_endpoint
                proposal,endpoint_refinement=refine_failed_endpoint(c,proposal,arm=arm,target=point,
                    paths=lambda x:model._native_tcp_paths(x,cal),zero_exact=zero_exact)
                report['ordinary_endpoint_refinement']=endpoint_refinement
            report.update(final_correction_bounds=final_bounds,denoising_step_trace=np.asarray(step_trace).tolist(),
                trace_fields=['noise_fraction','positive_cost','effective_strength','max_per_action_gradient_norm','max_normalized_step_correction','gradient_clipped','step_clipped','finite'])
        selected, guard = select_action(c, proposal, arm=arm, limits=model.limits, max_joint_delta_rad=.05)
        after = model._native_tcp_paths(selected, cal)[:, side]
        shift = float(np.max(np.linalg.norm(after-before, axis=1)))
        old_error = float(np.linalg.norm(before[-1]-goal)); new_error = float(np.linalg.norm(after[-1]-goal))
        gate = assess(state=state, decision=d, grasp_confirmed=bool(model.grasp_gate.confirmed),
            stage_guard=guide['stage_guard'], zero_exact=zero_exact, action_guard=guard,
            max_jaw_shift_m=shift, before_target_m=old_error, after_target_m=new_error)
        orientation_path_bound=float(np.max(np.sum(np.abs(selected[:,start:start+6]-c[:,start:start+6]),axis=1)))
        if v14 and orientation_path_bound>.15:
            gate={'accepted':False,'reason':'orientation_revolute_joint_path_bound'}
        report['orientation_cochange_upper_bound_rad']=orientation_path_bound
        original_improvement = native_distance-float(np.linalg.norm(after[-1]-point))
        if original_improvement < .0001:
            gate = {'accepted': False, 'reason': 'no_original_keypoint_improvement'}
        if gate['accepted'] and evidence.get('candidate_feasibility',{}).get('reason')=='unique_near_public_candidate_only':
            from pi05_candidate_feasibility_dev import no_vertical_deterioration
            vertical_ok, vertical=no_vertical_deterioration(model._native_tcp_paths(c,cal),model._native_tcp_paths(selected,cal),point,arm)
            report['candidate_feasibility_vertical_guard']=vertical
            if not vertical_ok:gate={'accepted':False,'reason':'candidate_feasibility_vertical_deterioration'}
        if v14 and gate['accepted']:
            from pi05_v14_geometric_verify import verify
            model.v14_budget.tool('public_geometric_verifier')
            verdict=verify(model,c,selected,cal,d,{'native_gate':gate,'condition_world_m':point.tolist(),'public_state':state,'stalled_native_candidate':evidence.get('candidate_feasibility',{}).get('reason')=='unique_near_public_candidate_only'})
            report['verification']=verdict
            if not verdict['approved']:gate={'accepted':False,'reason':'verifier_fallback'}
        if v14:
            model.v14_budget.release()
            report['target_mode_applied']=('comparison' if reference_path is not None else 'absolute') if gate['accepted'] else 'no_edit'
            report['native_sampler_mode']='v14_clean_late_adaptive'
        diagnostic = {'accepted': bool(gate['accepted']), 'strength': strength, 'execution_gate': gate,
            'action_guard': guard, 'max_jaw_shift_m': shift, 'target_distance_before_m': old_error,
            'target_distance_after_m': new_error, 'original_keypoint_improvement_m': original_improvement,
            'max_joint_edit_rad': float(np.max(np.abs(selected[:, start:start+6]-c[:, start:start+6])))}
        shadow = dict(diagnostic, guidance_strength=strength, strength_attempts=[diagnostic],
            zero_exact=zero_exact, observation_id=obs_id, stage_guard=guide['stage_guard'],
            executed='selected G1 point prefix' if gate['accepted'] else 'original candidate',
            scope='G1 point cost, mandatory static assumed-empty planner check; no full scene/contact guarantee')
        with (model.out/('agp_live_shadow_%04d.npz'%model.chunk)).open('xb') as stream:
            np.savez_compressed(stream, candidate=np.asarray(candidate), zero=np.asarray(zero),
                candidate_physical_native=physical, zero_physical_native=zero_physical,
                projected=np.asarray(projected), reference_world_m=np.asarray(reference),
                original_keypoint_world_m=point, effective_point_target_world_m=goal,
                sampling_point_target_world_m=sampling_goal,
                attempted_guided_native=selected,comparison_reference_world_m=np.asarray(reference_path) if reference_path is not None else np.empty((0,3)))
        return (selected if gate['accepted'] else c.copy()), dict(report,
            admission='agp_service_execution_accepted' if gate['accepted'] else 'agp_service_execution_rejected', shadow=shadow)
    except Exception as exc:
        return fallback('point_tool_rejected', error=type(exc).__name__+': '+str(exc)[:250])
