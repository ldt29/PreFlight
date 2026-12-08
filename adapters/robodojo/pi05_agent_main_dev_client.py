import argparse
from datetime import datetime
import importlib
import json
import os
import sys

from isaaclab.app import AppLauncher

MAX_INPROC_RESTARTS = 3

parser = argparse.ArgumentParser()
parser.add_argument("--task_name", type=str)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
parser.add_argument(
    "--env_cfg_type",
    type=str,
    required=True,
    help="config file name for evaluation",
)
parser.add_argument("--device_id", type=int, required=True, help="the device id for current process")
parser.add_argument(
    "--policy_name",
    type=str,
    required=True,
    help="XPolicyLab module name for deployment",
)
parser.add_argument("--port", type=int, required=True, help="the port for the policy WebSocket server")
parser.add_argument(
    "--host",
    type=str,
    default="localhost",
    help="IP address or hostname of the policy server. Defaults to localhost.",
)
parser.add_argument(
    "--protocol",
    choices=("ws",),
    default="ws",
    help=(
        "Env-to-policy transport. 'ws' is the default WebSocket protocol "
        "(msgpack frames over ws://host:port); also set as protocol: ws in deploy.yml."
    ),
)
parser.add_argument(
    "--policy_server_url",
    type=str,
    default="",
    help=(
        "Full WebSocket URL for the policy server (e.g. ws://127.0.0.1:9999). "
        "Built from --host and --port when omitted."
    ),
)
parser.add_argument(
    "--additional_info",
    type=str,
    required=True,
    help="additional information for the evaluation",
)


parser.add_argument("--seed", type=int, required=True, help="policy seed for eval")

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Safe to import before AppLauncher: env is a namespace package (no __init__)
# and GLOBAL_CONFIGS only imports os, so this pulls in no app-dependent code.
from env.global_configs import BENCHMARK, ROOT_DIR

task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")


class PhysXBrokenError(Exception):
    pass


class PhysXFatalError(Exception):
    pass


def get_monitor():
    return None


def _physx_monitor_needed(task_name) -> bool:
    """Enable the PhysX log monitor only for tasks whose Config declares a
    non-empty `Articulation` section (those bodies trigger the PhysX
    "Invalid PhysX transform" / CUDA failures we recover from). Read with a
    lightweight yaml load before AppLauncher; any failure falls back to
    enabled (fail-safe).
    """
    cfg_path = task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), task_name)
    try:
        import yaml

        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return bool(cfg.get("Articulation"))
    except Exception:
        return True


# Fix the run id for this entire eval invocation (across all in-process
# os.execv self-restarts and bash-level retries). When eval_policy.sh
# launches us it exports ROBODOJO_RUN_ID up-front; if a developer runs
# main.py directly we generate one here and propagate it via the
# environment so subsequent execv calls see the same value.
if not os.environ.get("ROBODOJO_RUN_ID"):
    os.environ["ROBODOJO_RUN_ID"] = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

enable_monitor = _physx_monitor_needed(args_cli.task_name)
print(f"[main] PhysX monitor enabled={enable_monitor} (task={args_cli.task_name})")
if enable_monitor:
    # Start before AppLauncher so Kit inherits the redirected stdout/stderr fds.
    from src.eval_client.physx_warning_monitor import (
        PhysXBrokenError,
        PhysXFatalError,
        get_monitor,
    )

    get_monitor().start(enabled=True)

# Camera frames must not lag physics: make each Kit update wait for its frame.
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

add_zero_delay_kit_args(args_cli)

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from omegaconf import OmegaConf

from env.global_configs import *
from src.eval_client.eval_env import create_eval_env
from utils.cluttered_generator import UnStableError
from utils.load_file import load_yaml
from utils.pipeline_utils import *

BENCHMARK_PATH = os.path.join(ROOT_DIR, "task", BENCHMARK)


def _eval_batch_from_deploy(policy_name):
    deploy_yml_path = os.path.join(ROOT_DIR, "XPolicyLab", "policy", policy_name, "deploy.yml")
    deploy_yml = load_yaml(deploy_yml_path) if os.path.isfile(deploy_yml_path) else {}
    return bool(deploy_yml.get("eval_batch", False))


def _resume_manifest_path(eval_cfg, run_id):
    """Mirror of EvalEnv.resume_manifest_path() so we can load BEFORE
    constructing the env. Keeping the layout aligned avoids drift between
    the writer and reader paths.
    """
    return os.path.join(
        "eval_result",
        BENCHMARK,
        eval_cfg["task_name"],
        eval_cfg["policy_name"],
        eval_cfg["config_name"],
        f"{eval_cfg.get('seed', 0)}_{eval_cfg.get('additional_info', '')}",
        f"_resume_{run_id}.json",
    )


def _load_resume_manifest(eval_cfg, run_id):
    """Return parsed manifest dict, or None if no resume is in progress."""
    path = _resume_manifest_path(eval_cfg, run_id)
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
    except Exception as e:
        print(f"[main] failed to load resume manifest at {path}: {e}; ignoring.")
        return None
    print(
        f"[main] resuming from manifest {path} "
        f"(success={data.get('success_nums')} fail={data.get('fail_nums')} "
        f"completed={len(data.get('completed_layout_ids') or [])} "
        f"abandoned={len(data.get('abandoned_layout_ids') or [])} "
        f"restart_count={data.get('restart_count', 0)})"
    )
    return data


def _delete_resume_manifest(env):
    """Best-effort cleanup at normal completion. Failure is non-fatal."""
    try:
        path = env.resume_manifest_path()
    except Exception:
        return
    try:
        if os.path.exists(path):
            os.unlink(path)
            print(f"[main] removed resume manifest {path} (eval completed)")
    except Exception as e:
        print(f"[main] failed to unlink resume manifest {path}: {e}")


def _close_model_client(env):
    """Best-effort graceful close for policy communication."""
    try:
        model_client = getattr(env, "model_client", None)
        close = getattr(model_client, "close", None)
        if callable(close):
            close()
    except Exception as e:
        print(f"[main] failed to close model client: {e}")


def _restart_or_exit(env, simulation_app, fatal_msg):
    """Persist progress and either os.execv-restart or sys.exit(99).

    Bounded by ROBODOJO_FATAL_RESTART_COUNT env var so a persistent hardware
    failure cannot put us in an infinite loop. The bash retry loop in
    eval_policy.sh provides a second layer of bounded restarts.
    """
    restart_count = int(os.environ.get("ROBODOJO_FATAL_RESTART_COUNT", "0")) + 1
    try:
        env.persist_resume_manifest(restart_count=restart_count)
    except Exception as e:
        print(f"[FATAL] persist_resume_manifest failed: {e}")
    print(
        f"[FATAL] PhysX kernel failure detected: {fatal_msg}; persisted manifest. "
        f"In-process restart attempt {restart_count}/{MAX_INPROC_RESTARTS}."
    )
    try:
        simulation_app.close()
    except Exception:
        pass
    if restart_count <= MAX_INPROC_RESTARTS:
        os.environ["ROBODOJO_FATAL_RESTART_COUNT"] = str(restart_count)
        print(f"[FATAL] os.execv self-restart with run_id={os.environ.get('ROBODOJO_RUN_ID')}")
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, [sys.executable] + sys.argv)
    print(f"[FATAL] in-process restart cap reached ({MAX_INPROC_RESTARTS}); exiting with rc=99 for bash-level retry.")
    sys.exit(99)


def _exit_for_shell_restart(env, fatal_msg):
    """Persist progress, then let eval_policy.sh restart a fresh process."""
    restart_count = int(os.environ.get("ROBODOJO_FATAL_RESTART_COUNT", "0"))
    try:
        env.persist_resume_manifest(restart_count=restart_count)
    except Exception as e:
        print(f"[FATAL] persist_resume_manifest failed: {e}")
    print(f"[FATAL] PhysX requested shell-level restart: {fatal_msg}; exiting with rc=99 for bash-level retry.")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(99)


def main():
    """Assemble the env config, build the eval env, and run the eval loop with
    PhysX crash/resume recovery until the requested episode count is reached.
    """
    task_name = args_cli.task_name
    num_envs = args_cli.num_envs
    eval_cfg_name = args_cli.env_cfg_type
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, eval_cfg_name + ".yml"))
    eval_cfg["task_name"] = task_name
    eval_cfg["num_envs"] = num_envs
    eval_cfg["device_id"] = args_cli.device_id
    eval_batch = _eval_batch_from_deploy(args_cli.policy_name)
    eval_cfg["eval_batch"] = eval_batch
    eval_cfg["policy_name"] = args_cli.policy_name
    eval_cfg["additional_info"] = args_cli.additional_info
    eval_cfg["seed"] = args_cli.seed
    eval_cfg["physx_monitor_enabled"] = enable_monitor

    deploy_cfg = {}
    deploy_cfg["policy_name"] = args_cli.policy_name
    deploy_cfg["port"] = args_cli.port
    deploy_cfg["host"] = args_cli.host
    deploy_cfg["protocol"] = args_cli.protocol
    deploy_cfg["policy_server_url"] = args_cli.policy_server_url or f"ws://{args_cli.host}:{args_cli.port}"
    deploy_cfg["evaluation_id"] = os.environ["ROBODOJO_RUN_ID"]
    deploy_cfg["trial_id"] = f"{task_name}-{os.environ['ROBODOJO_RUN_ID']}"
    deploy_cfg["action_case_id"] = f"{task_name}_case"
    deploy_cfg["repeat_index"] = None
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
            "scene": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "scene",
                    eval_cfg["config"]["scene"] + ".yml",
                )
            ),
            "camera": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "camera",
                    eval_cfg["config"]["camera"] + ".yml",
                )
            ),
            "robot": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "robot",
                    eval_cfg["config"]["robot"] + ".yml",
                )
            ),
            "task_env": load_yaml(task_registry.task_config_path(os.path.join(BENCHMARK_PATH, "config"), task_name)),
            "eval_cfg": eval_cfg,
            "deploy_cfg": deploy_cfg,
        }
    )
    # Additional simulated head depth for this isolated full-episode condition.
    eval_cfg["observation"]["vision"]["depth"] = True
    OmegaConf.update(env_cfg, "eval_cfg.observation.vision.depth", True, force_add=True)
    OmegaConf.update(env_cfg, "camera.annotator.cam_head.distance_to_image_plane_capture", {"type":"distance_to_image_plane","device":"cpu"}, force_add=True)
    if os.environ.get('MG_AGENT_RGBD','0')=='1':
        for _view in ('cam_left_wrist','cam_right_wrist'):
            OmegaConf.update(env_cfg, 'camera.annotator.'+_view+'.distance_to_image_plane_capture',
                             {'type':'distance_to_image_plane','device':'cpu'}, force_add=True)
    capped_num_envs = resolve_random_task_num_envs(task_name, num_envs, env_cfg.sim)
    if capped_num_envs != num_envs:
        print(
            f"[main] Random task {task_name}: num_envs capped "
            f"{num_envs} -> {capped_num_envs} "
        )
    num_envs = capped_num_envs
    if not eval_batch and num_envs != 1:
        print(
            f"[main] eval_batch=false in XPolicyLab/policy/{args_cli.policy_name}/deploy.yml; "
            f"forcing num_envs {num_envs} -> 1"
        )
        num_envs = 1
    eval_cfg["num_envs"] = num_envs
    OmegaConf.update(env_cfg, "sim.scene.num_envs", num_envs, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", num_envs, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, eval_num = process_config(env_cfg, task_name=task_name)
    from pi05_render_config import apply as apply_render_config,verify_initialized as verify_render_config,configure_runtime as configure_render_runtime
    render_aa=apply_render_config(env_cfg,os.environ.get('MG_RENDER_AA','default'))
    print('MEMGUIDE_RENDER_AA',render_aa,flush=True)

    if os.environ.get("EVAL_NUM"):
        _env_eval_num = os.environ.get("EVAL_NUM")
        if str(_env_eval_num).lower() != "native":
            eval_num = min(int(_env_eval_num), int(eval_num))
    eval_cfg["eval_num"] = eval_num

    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        eval_cfg["observation"].get("collect_freq", 0),
        force_add=True,
    )

    env_cfg.sim.seed = [0 for _ in range(num_envs)]
    run_id = os.environ["ROBODOJO_RUN_ID"]
    resume_state = _load_resume_manifest(eval_cfg, run_id)
    # Diagnostic only: change material source for the camera stand, not other assets.
    import env.scene_manager.objects.geometry as geometry_module
    original_add_reference = geometry_module.add_reference_to_stage
    def diagnostic_reference(*args, **kwargs):
        candidate=kwargs.get("usd_path")
        if candidate and str(candidate).replace("\\", "/").endswith("/Assets/Object/RoboDojo/Geometry/camera_stand/00000/object.usd"):
            kwargs["usd_path"]=os.environ["MG_LOCAL_STAND_USDA"]
            print("MATERIAL_DIAGNOSTIC_STAND_SUBSTITUTED",flush=True)
        return original_add_reference(*args, **kwargs)
    geometry_module.add_reference_to_stage=diagnostic_reference
    # Prospective evaluation profile: keep native heartbeat handling while its
    # payload entropy no longer consumes simulator-global Python RNG.
    from pi05_transport_ping_rng import install as _install_ping_entropy, status as _ping_entropy_status
    from pathlib import Path as _TransportPath
    _transport_out = _TransportPath(os.environ['MG_RUNTIME_OUT']).parent
    _install_ping_entropy()
    env = create_eval_env(env_cfg, simulation_app, resume_state=resume_state)
    with (_transport_out / 'transport_rng_initial.json').open('x') as _transport_stream:
        json.dump(_ping_entropy_status(), _transport_stream, indent=2)
    print('MEMGUIDE_TRANSPORT_PING_RNG_ISOLATED', json.dumps(_ping_entropy_status()), flush=True)
    import carb
    render_settings=carb.settings.get_settings()
    configure_render_runtime(render_aa,render_settings)
    # Select a committed, content-verified native DEV layout; scoring is unchanged.
    from pi05_dev_registration import validate_layout
    import hashlib
    layout = validate_layout(os.environ['MG_REGISTERED_PLAN'], args_cli.seed, int(os.environ['MG_DEV_LAYOUT']), os.environ['MG_MODE'])
    evaluation_split = json.load(open(os.environ['MG_REGISTERED_PLAN']))['split']
    info = env.seed_manager.seed_info.get(layout['layout_index'])
    if info is None or os.path.realpath(info['scene_layout']) != os.path.realpath(layout['path']):
        raise RuntimeError('native seed manager layout differs from registration')
    with open(info['scene_layout'], 'rb') as fh:
        if hashlib.sha256(fh.read()).hexdigest() != layout['sha256']:
            raise RuntimeError('registered layout content changed')
    env.seed_manager.seed_list = [layout['layout_index']]
    env.seed_manager.idx = 0
    env.seed_manager.ed_idx = 1
    from pi05_ws_failfast import set_request_deadline
    set_request_deadline(env.model_client, 420.0)
    eval_time = env.success_nums + env.fail_nums
    if eval_time >= eval_num:
        # Already complete on resume - nothing left to do.
        env.env_seeds = None
    else:
        env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num - eval_time)
    while env.env_seeds is not None:
        retry_round = False
        if enable_monitor:
            get_monitor().reset()
        bad_envs = None
        try:
            env.reset(seed=env.env_seeds)
            verify_render_config(env,render_aa,render_settings)
            # Evaluator-only; no private state is passed to policy.
            import importlib.util as _private_import
            _spec=_private_import.spec_from_file_location("eval_private_snapshot",os.environ["MG_EVAL_PRIVATE_MODULE"])
            _module=_private_import.module_from_spec(_spec);_spec.loader.exec_module(_module)
            _module.write_snapshot(env,os.environ["MG_EVAL_PRIVATE_OUT"])
            # Robot/camera calibration only; no object pose, reward, or success input.
            import numpy as np, hashlib
            from pathlib import Path
            from PIL import Image
            original_observe=env.get_obs_batch
            def calibrated_observe(env_idx_list=None,last_frame=False):
                data=original_observe(env_idx_list=env_idx_list,last_frame=last_frame)
                for obs in data:
                    if obs.get('env_idx')!=0: raise ValueError('one environment only')
                    camera=env.camera_manager;names=camera.camera_names[0]
                    index=names.index('cam_head')
                    cal={'intrinsic':camera.get_camera_intrinsics(index,0).tolist(),
                         'camera_to_world':camera.get_camera_extrinsics(index,0).tolist()}
                    if os.environ.get('MG_AGENT_RGBD','0')=='1':
                        from pi05_rgbd_packet import camera_calibrations
                        cal['views']={name:{key:value.tolist() for key,value in item.items()}
                                      for name,item in camera_calibrations(camera,env_idx=0).items()}
                    rm=env.robot_manager
                    # Public frame calibration only. The existing SDK EE
                    # observations are env-relative in position, world in
                    # orientation; retain this origin for a record-only trace.
                    if os.environ.get('MG_PUBLIC_ROBOT_TRACE','0')=='1' or os.environ.get('MG_EXECUTION_STANDOFF','0')=='1':
                        cal['env_origin_world_m']=rm.scene.env_origins[0].detach().cpu().numpy().tolist()
                    for robot in rm.robot_list:
                        if robot.type!='target' or robot.robot_type!='arm':continue
                        entity=rm.robot_key[rm.robot_list.index(robot)]
                        arm=robot.arm_name.split('_')[0]
                        cal[arm+'_root_world_wxyz']=entity.data.root_link_pose_w[0].detach().cpu().numpy().tolist()
                    obs['memguide_calibration']=cal
                    if os.environ.get('MG_EXECUTION_STANDOFF','0')=='1':
                        obs['memguide_dispatch_counter']=int(env.take_action_cnt[0])
                return data
            env.get_obs_batch=calibrated_observe
            # The actor receives only policy observations plus camera/robot calibration.
            # The official evaluator owns termination and success; its result is
            # written only after the episode completes, never sent to the actor.
            current=env.get_obs_batch(env_idx_list=[0]);first=current[0]
            initial_hash=hashlib.sha256(np.asarray(first["vision"]["cam_head"]["color"]).tobytes()).hexdigest()
            # Evaluator-side dispatch receipts never enter policy observations.
            from pi05_dispatch_receipts import DispatchReceipts
            with (_transport_out / 'dispatch_receipts.jsonl').open('x') as _dispatch_stream:
                def _emit_dispatch_receipt(row):
                    _dispatch_stream.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
                    _dispatch_stream.flush()
                _dispatch_receipts=DispatchReceipts(_emit_dispatch_receipt,lambda:int(env.take_action_cnt[0]))
                _dispatch_originals=_dispatch_receipts.install(env)
                _close_execution=None
                if os.environ.get('MG_EXECUTION_STANDOFF','0')=='1':
                    from pi05_execution_client import install as _install_execution
                    _close_execution=_install_execution(env,_dispatch_receipts,_dispatch_originals)
                try:
                    env.run_eval()
                except BaseException:
                    _dispatch_receipts.close('evaluation_raised')
                    raise
                else:
                    if _close_execution is not None:_close_execution()
                    _dispatch_receipts.close('evaluation_returned')
            with (_transport_out / 'transport_rng_final.json').open('x') as _transport_stream:
                json.dump(_ping_entropy_status(), _transport_stream, indent=2)
            details=env.eval_result.get("details",{})
            if len(details)!=1 or int(env.success_nums)+int(env.fail_nums)!=1 or int(env.unstable_nums)!=0:
                raise RuntimeError("episode evaluator did not report exactly one stable result")
            entry=next(iter(details.values()))
            if type(entry.get("success")) is not bool:
                raise RuntimeError("missing boolean official success")
            output=Path(os.environ["MG_FULL_OUT"]);output.mkdir(exist_ok=False,parents=True)
            result={"scope":"full single-layout simulator "+evaluation_split+" episode with modified stand material and extra head depth; official evaluator only after completion",
                    "layout_id":int(entry["layout_id"]),"success":entry["success"],
                    "executed_steps":int(env.take_action_cnt[0]),"initial_head_sha256":initial_hash,"render_aa":render_aa,
                    "success_count":int(env.success_nums),"failure_count":int(env.fail_nums),"unstable_count":int(env.unstable_nums),
                    "official_result_path":str(Path(env.save_dir)/"_result.json")}
            with (output/"episode.json").open("x") as f:json.dump(result,f,indent=2,allow_nan=False)
            print("MEMGUIDE_FULL_EPISODE_COMPLETE",json.dumps(result),flush=True)
            # Artifacts and official results are closed before bypassing Kit teardown.
            os._exit(0)

        except PhysXFatalError as e:
            # Unrecoverable: GPU/CUDA context is dead. Persist progress
            # and re-exec (or sys.exit(99) for bash to restart).
            if not enable_monitor:
                raise
            if get_monitor().requires_shell_restart():
                _exit_for_shell_restart(env, str(e))
            _restart_or_exit(env, simulation_app, str(e))

        except PhysXBrokenError as e:
            # Monitor caught the warning in time.
            bad_envs = sorted(e.broken_envs)

        except UnStableError:
            env.seed_manager.eval_step()
        except Exception as e:
            import traceback

            print(
                f"[Eval] unhandled exception during reset/run_eval: {type(e).__name__}: {e}",
                flush=True,
            )
            traceback.print_exc()
            raise  # Fail this diagnostic episode on unhandled errors.

        if bad_envs is not None:
            # Abandon broken-env seeds, refill from the seed queue, and
            # retry this round iff there is at least one real seed left.
            bad_seeds = env.get_seeds_for_envs(bad_envs)
            env.abandoned_seeds.update(bad_seeds)

            replacements = env.seed_manager.get_seeds(max_count=len(bad_envs)) or []
            bad_env_set = set(bad_envs)
            new_batch = [None] * env.num_envs
            for env_idx, seed in env.current_env_seed_map.items():
                if env_idx not in bad_env_set:
                    new_batch[env_idx] = seed
            for k, env_idx in enumerate(bad_envs):
                if k < len(replacements):
                    new_batch[env_idx] = replacements[k]
            env.env_seeds = new_batch

            real_remaining = sum(1 for s in env.env_seeds if s is not None)
            print(
                f"[PhysX] broken envs={bad_envs} -> abandon seeds={sorted(bad_seeds)}; "
                f"refill from queue={replacements}; new batch={env.env_seeds}; "
                f"real_remaining={real_remaining}"
            )
            env.close()
            if real_remaining == 0:
                print("[PhysX] no real seeds remaining in this batch, advancing.")
                retry_round = False
            else:
                retry_round = True

        if retry_round:
            continue

        print(f"Success nums: {env.success_nums}, Fail nums: {env.fail_nums}, Unstable nums: {env.unstable_nums}")
        eval_time = env.success_nums + env.fail_nums
        if eval_time >= eval_num:
            break

        env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num - eval_time)
        if env.env_seeds is None:
            print("No more seeds to run, exiting.")
            break

        env.close()

    _delete_resume_manifest(env)
    _close_model_client(env)
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
