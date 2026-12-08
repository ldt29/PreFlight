"""Prospective randomized, same-device DEV blocks; no actor changes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import shlex
import re

from pi05_agent_main_wave import ROOT, OLD, ARMS, registrations


def archive(repo, rev, output):
    output.mkdir()
    proc = subprocess.Popen(['git', 'archive', rev], cwd=repo, stdout=subprocess.PIPE)
    subprocess.run(['tar', '-xf', '-', '-C', str(output)], stdin=proc.stdout, check=True)
    if proc.wait():
        raise RuntimeError('archive failed')
    return output


def make_script(template, source, planner, run, layout, arm, run_id, plan_name, runtime_env=None, task='stack_blocks', eval_seed=2, registered_plan=None, frozen_actor_commit=None, service_ports=None, runtime_actor_commit=None,task_catalog=None):
    text = template.replace('S=' + OLD, 'S=' + str(run)).replace('W=$S/locked_guide', 'W=' + str(source)).replace('PS=$S/locked_service', 'PS=' + str(planner))
    text = text.replace('CACHE_ROOT="$B/isaac_cache_shared"', 'CACHE_ROOT="$S/isaac_cache"')
    text = text.replace('for mode in agent; do', f'export MG_REGISTERED_PLAN="{source}/{plan_name}" MG_DEV_LAYOUT={layout} MG_RENDER_AA=default\nfor mode in {arm}; do')
    if registered_plan is not None:
        if not re.fullmatch('[0-9a-f]{40}', frozen_actor_commit or ''):
            raise ValueError('explicit frozen actor required for an external held-out plan')
        text = text.replace(f'MG_REGISTERED_PLAN="{source}/{plan_name}"', 'MG_REGISTERED_PLAN=' + shlex.quote(str(registered_plan)))
        text = text.replace('ulimit -c 0\n', 'ulimit -c 0\nexport MG_EVAL_ACTOR_COMMIT=' + frozen_actor_commit + '\n', 1)
    text = text.replace('if [ "$mode" = agent ]; then', 'if [ "$mode" != baseline ]; then')
    text = text.replace("export MG_OBJECT_ROLE='source bowl' MG_DESTINATION_ROLE='destination bowl'", 'unset MG_OBJECT_ROLE MG_DESTINATION_ROLE MG_MULTI_OBJECT\nexport MG_DYNAMIC_ROLES=1')
    text = text.replace('$S/runtime_server.py', '$W/pi05_agent_main_dev_server.py').replace('$S/runtime_client_seed2_layout13.py', '$W/pi05_agent_main_dev_client.py')
    if type(eval_seed) is not int or eval_seed<0:
        raise ValueError('invalid benchmark task/eval seed')
    from pi05_holdout_registration import task_scope
    task_scope([task],{'native_task_catalog':task_catalog})
    text = text.replace('--task stack_bowls ', f'--task {task} ').replace('task_name=stack_bowls ', f'task_name={task} ').replace('--task_name stack_bowls ', f'--task_name {task} ')
    text = text.replace('--seed 2 ',f'--seed {eval_seed} ')
    text = text.replace('agent_main_dojo_no_age_${mode}_20261109_001', run_id).replace('agent_main_dojo_no_age001_$mode', run_id)
    text = text.replace('assert json.load(open(sys.argv[1]))["layout_id"]==13', 'import os; assert json.load(open(sys.argv[1]))["layout_id"]==int(os.environ["MG_DEV_LAYOUT"])')
    if runtime_actor_commit is not None:
        if not re.fullmatch('[0-9a-f]{40}', runtime_actor_commit):
            raise ValueError('explicit runtime actor commit required')
        text = text.replace('ulimit -c 0\n', 'ulimit -c 0\nexport MG_RUNTIME_ACTOR_COMMIT=' + runtime_actor_commit + '\n', 1)
    runtime_env = runtime_env or {}
    flags={'MG_SOURCE_CANDIDATE_PRIOR','MG_INDEXED_NOMINATION','MG_PUBLIC_ROBOT_TRACE',
           'MG_AGENT_RGBD','MG_APPROACH_ONLY','MG_EXECUTION_STANDOFF','MG_V14_INITIAL_APPROACH','MG_V15_GEOMETRY_PRIOR','MG_V15_TOOL_USE',
           'MG_AGENT_V15','MG_AGENT_V14','MG_G1_POINT'}
    permitted={k:{'0','1'} for k in flags}
    permitted.update(MG_RUNTIME_MODEL={'gpt-6.1-terra','gpt-6-astra'},
                     MG_STAND_OFF_M={'.02'},MG_TRACKING_MARGIN_M={'.007'},
                     MG_G1_COST_HORIZON={'8','16'},MG_G1_POINT_AXES={'xyz','xy'},
                     MG_G1_POINT_TARGET_PROFILE={'semantic','native_height'},MG_G1_POINT_Z_WEIGHT={'1','0.1'},MG_G1_POINT_TEMPORAL={'endpoint','prefix_mean'})
    from pi05_native_autotune import PATH_KEY, HASH_KEY, profile_env
    if PATH_KEY in runtime_env or HASH_KEY in runtime_env:
        cache = profile_env(runtime_env.get(PATH_KEY, ''), runtime_env.get(HASH_KEY))
        permitted.update({k: {v} for k, v in cache.items()})
    if any(k not in permitted or v not in permitted[k] for k,v in runtime_env.items()):
        raise ValueError('unsupported runtime experiment flag')
    if runtime_env.get('MG_EXECUTION_STANDOFF')=='1' and any(runtime_env.get(k)!='1' for k in ('MG_AGENT_RGBD','MG_APPROACH_ONLY')):
        raise ValueError('execution profile requires RGB-D approach-only')
    if runtime_env.get('MG_V14_INITIAL_APPROACH')=='1' and any(runtime_env.get(k)!='1' for k in ('MG_AGENT_RGBD','MG_APPROACH_ONLY','MG_EXECUTION_STANDOFF')):
        raise ValueError('initial approach entry requires RGB-D and guarded approach-only execution')
    exports = ''.join('export ' + k + '=' + shlex.quote(v) + '\n' for k, v in sorted(runtime_env.items()))
    text = text.replace('ulimit -c 0\n', 'ulimit -c 0\n' + exports, 1)
    if service_ports is not None:
        if not isinstance(service_ports, dict) or set(service_ports) != {'ground', 'planner', 'policy'} or any(type(v) is not int or not 1024 < v < 65536 for v in service_ports.values()) or len(set(service_ports.values())) != 3:
            raise ValueError('three distinct registered service ports required')
        old_ports = 'GROUND_PORT=$(free_port)\nPLAN_PORT=$(free_port)\n[ "$GROUND_PORT" != "$PLAN_PORT" ]'
        old_policy = 'port=$(bash "$P/XPolicyLab/utils/get_free_port.sh")'
        if text.count(old_ports) != 1 or text.count(old_policy) != 1:
            raise ValueError('port assignment template changed')
        port_check = '''"$B/miniforge3/envs/rpent_robotwin/bin/python" - "$GROUND_PORT" "$PLAN_PORT" POLICY_PORT <<'REGISTEREDPORTS'
import socket,sys
ports=list(map(int,sys.argv[1:]))
with open('/proc/sys/net/ipv4/ip_local_port_range') as stream:
 low,high=map(int,stream.read().split())
if any(low<=p<=high for p in ports):
 raise RuntimeError('registered service ports overlap host ephemeral range')
sockets=[]
try:
 for port in ports:
  sock=socket.socket();sockets.append(sock);sock.bind(('127.0.0.1',port))
finally:
 for sock in sockets:sock.close()
REGISTEREDPORTS'''.replace('POLICY_PORT', str(service_ports['policy']))
        replacement = ('GROUND_PORT=' + str(service_ports['ground']) + '\nPLAN_PORT=' + str(service_ports['planner']) + '\n' + port_check)
        text = text.replace(old_ports, replacement).replace(old_policy, 'port=' + str(service_ports['policy']))
    if OLD in text or '==13' in text or f'for mode in {arm}; do' not in text:
        raise ValueError('incomplete script substitution')
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--protocol', default='pi05_physical_pair_protocol.json')
    parser.add_argument('--hold-all', action='store_true')
    args = parser.parse_args()
    repo = Path(__file__).resolve().parent
    if subprocess.check_output(['git', 'status', '--porcelain'], cwd=repo, text=True).strip():
        raise ValueError('source must be clean and committed')
    commit = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    if Path(args.protocol).name != args.protocol:
        raise ValueError('protocol must be a committed source basename')
    protocol_raw = (repo / args.protocol).read_bytes()
    protocol = json.loads(protocol_raw)
    arms = protocol.get('arms', ['baseline', 'agent'])
    if len(set(arms))!=len(arms) or any(arm not in ARMS for arm in arms):
        raise ValueError('invalid registered arm set')
    if any(len(block['order'])!=len(arms) or set(block['order'])!=set(arms) for block in protocol['blocks']):
        raise ValueError('each block must execute each registered arm exactly once')
    run_tag = protocol.get('run_tag', '20261110_001')
    if not re.fullmatch('[A-Za-z0-9_]+', run_tag):
        raise ValueError('invalid registered run tag')
    queue_prefix = protocol.get('queue_prefix', '0000_p1_')
    if not re.fullmatch('0000_p1_[A-Za-z0-9_]*', queue_prefix):
        raise ValueError('invalid queue prefix')
    rev = subprocess.check_output(['git', 'rev-parse', protocol['runtime_rev']], cwd=repo, text=True).strip()
    held_out = protocol.get('split') == 'HELD_OUT'
    v15_bundle = None
    if not held_out and any(protocol.get('runtime_env', {}).get(k) == '1' for k in ('MG_AGENT_V15','MG_AGENT_V14','MG_G1_POINT')):
        raise ValueError('v1.5 DEV uses its dedicated registrar; frozen wiring requires HELD_OUT')
    if held_out:
        from pi05_holdout_registration import read_bound, validate, verify_layout_bytes
        plan = read_bound(protocol['evaluation_plan'])
        validate(plan, actor_commit=rev)
        from pi05_heldout_cohort import validate_orders
        validate_orders(plan, protocol)
        raw = Path(protocol['evaluation_plan']['path']).read_bytes()
        if hashlib.sha256(raw).hexdigest() != protocol['evaluation_plan']['sha256'] or json.loads(raw) != plan:
            raise ValueError('evaluation plan changed during registration')
        if set(arms) != {'baseline', 'observation_guidance', 'candidate_no_feedback', 'agent'}:
            raise ValueError('held-out blocks require all four arms')
        freeze = read_bound(plan['freeze_manifest'])
        if freeze.get('runtime_env') != protocol.get('runtime_env', {}) or freeze.get('render_aa') != protocol.get('render_aa'):
            raise ValueError('held-out runtime settings differ from freeze')
        expected_planner = subprocess.check_output(['git', 'rev-parse', 'a3b8e34'], cwd=ROOT / 'models_3d/agent_main_agp_service_no_age_20261109_001', text=True).strip()
        if freeze.get('planner_commit') != expected_planner:
            raise ValueError('held-out planner differs from freeze')
        from pi05_v15_launch_bundle import load as load_v15_bundle, verify_git_source
        v15_bundle = load_v15_bundle(freeze, protocol.get('runtime_env', {}))
        if v15_bundle is not None:
            verify_git_source(v15_bundle, repo, rev)
            base_port = protocol.get('service_port_base')
            if (type(base_port) is not int or base_port < 1025
                    or base_port + 12 * len(plan['layout_files']) > 32768):
                raise ValueError('frozen v1.5 requires registered service ports')
        # Metadata/provenance checks precede the first held-out layout read.
        jobs = [(row, arm) for row in verify_layout_bytes(plan, actor_commit=rev) for arm in arms]
    else:
        raw = subprocess.check_output(['git', 'show', rev + ':' + protocol['plan']], cwd=repo)
        plan = json.loads(raw)
        jobs = registrations(plan, arms, dynamic_roles=True)
    if protocol['task']!=plan['tasks'][0]:
        raise ValueError('protocol/task disagreement')
    layouts = {row['layout_index']: row for row, arm in jobs}
    selected_layouts = {b['layout'] for b in protocol['blocks']}
    if len(selected_layouts) != len(protocol['blocks']) or not selected_layouts <= set(layouts):
        raise ValueError('protocol/layout disagreement')
    if held_out and selected_layouts != set(layouts):
        raise ValueError('held-out protocol must include every registered reset')
    if selected_layouts != set(layouts):
        parent = protocol.get('retry_of')
        if not isinstance(parent, dict):
            raise ValueError('partial layout blocks require explicit registered retry provenance')
        parent_raw = (Path(parent['wave']) / 'protocol.json').read_bytes()
        if hashlib.sha256(parent_raw).hexdigest() != parent['protocol_sha256']:
            raise ValueError('parent protocol changed')
        parent_protocol = json.loads(parent_raw)
        parent_orders = {b['layout']: b['order'] for b in parent_protocol['blocks']}
        if any(parent_orders[b['layout']] != b['order'] for b in protocol['blocks']) or protocol['runtime_rev'] != parent_protocol['runtime_rev']:
            raise ValueError('retry must preserve assigned order and runtime')
    jobs = [(row, arm) for row, arm in jobs if row['layout_index'] in selected_layouts]
    port_base = protocol.get('service_port_base')
    if port_base is not None and (type(port_base) is not int or port_base < 1025 or port_base + 3 * len(jobs) > 32768):
        raise ValueError('registered service port range must be below32768')
    args.output.mkdir(parents=True, exist_ok=False)
    source = archive(repo, rev, args.output / 'locked_guide')
    if v15_bundle is not None:
        from pi05_v15_launch_bundle import verify_source
        verify_source(v15_bundle, source)
    service = ROOT / 'models_3d/agent_main_agp_service_no_age_20261109_001'
    service_rev = subprocess.check_output(['git', 'rev-parse', 'a3b8e34'], cwd=service, text=True).strip()
    planner = archive(service, service_rev, args.output / 'locked_service')
    (args.output / 'protocol.json').write_bytes(protocol_raw)
    external_plan = None
    if held_out:
        external_plan = args.output / 'registered_evaluation_plan.json'
        with external_plan.open('xb') as stream:
            stream.write(raw)
    template = (source / 'pi05_agent_main_wave_template.sh').read_text()
    pending = []
    episode_ordinal = 0
    for block in protocol['blocks']:
        idx = block['layout']
        pair_id = f'agent_dojo_physical_block_layout{idx}_{run_tag}'
        block_dir = args.output / 'blocks' / str(idx)
        block_dir.mkdir(parents=True)
        # Four cards are reserved throughout; the second is always the simulator.
        wrapper = ['#GPUS=4', '#!/bin/bash', 'set -uo pipefail', 'ulimit -c 0',
                   'IFS=, read -r policy_card sim_card ground_card plan_card <<< "$CUDA_VISIBLE_DEVICES"',
                   f'nvidia-smi -i "$sim_card" --query-gpu=uuid,driver_version,name --format=csv,noheader > {shlex.quote(str(block_dir / "sim_device.txt"))}',
                   'block_rc=0']
        for arm in block['order']:
            run = args.output / 'jobs' / str(idx) / arm
            run.mkdir(parents=True)
            run_id = pair_id + '_' + arm
            name = run_id + '.sh'
            ports = dict(zip(('ground', 'planner', 'policy'), range(port_base + episode_ordinal * 3, port_base + episode_ordinal * 3 + 3))) if port_base is not None else None
            episode_ordinal += 1
            script = make_script(template, source, planner, run, idx, arm, run_id, protocol.get('plan', 'external_plan.json'), protocol.get('runtime_env'), plan['tasks'][0], plan['native_eval_seed'], registered_plan=external_plan, frozen_actor_commit=rev if held_out else None, service_ports=ports, runtime_actor_commit=rev,task_catalog=plan.get('native_task_catalog'))
            if v15_bundle is not None:
                from pi05_v15_launch_bundle import decorate
                script = decorate(script, v15_bundle, ports)
            path = run / name
            path.write_text(script)
            subprocess.run(['bash', '-n', str(path)], check=True)
            registration = {'run_id': run_id, 'pair_id': pair_id, 'pair_order': block['order'], 'split': 'DEV tuning', 'task': plan['tasks'][0], 'eval_seed': plan['native_eval_seed'], 'layout': layouts[idx], 'arm': arm, 'commit': rev, 'launcher_commit': commit, 'planner_commit': service_rev,'plan_sha256': hashlib.sha256(raw).hexdigest(), 'dynamic_roles': True, 'gpu_allocation': 4, 'render_aa': 'default', 'age_guard': 'none; telemetry only', 'queue': protocol['queue'], 'job_sha256': hashlib.sha256(script.encode()).hexdigest(), 'pair_protocol_sha256': hashlib.sha256(protocol_raw).hexdigest()}
            registration['runtime_env'] = protocol.get('runtime_env', {})
            if ports is not None:
                registration['registered_service_ports'] = ports
            if held_out:
                registration.update(split='HELD_OUT', freeze_manifest=plan['freeze_manifest'], tuning_registry=plan['tuning_registry'], frozen_actor_commit=rev)
            if v15_bundle is not None:
                registration['v15_runtime_bundle'] = v15_bundle['bound_reference']
            with (run / 'registration.json').open('x') as stream:
                json.dump(registration, stream, indent=2)
            rc_path = block_dir / (arm + '.rc')
            wrapper += [f'nvidia-smi -i "$sim_card" --query-gpu=uuid,driver_version,name --format=csv,noheader > {shlex.quote(str(block_dir / (arm + "_sim_device.txt")))}', f'bash {shlex.quote(str(path))}', 'arm_rc=$?', f'printf "%s\\n" "$arm_rc" > {shlex.quote(str(rc_path))}', 'if [ "$arm_rc" -ne 0 ]; then block_rc=$arm_rc; fi']
        wrapper += ['exit "$block_rc"']
        wrapper_path = block_dir / (queue_prefix + pair_id + '.sh')
        wrapper_path.write_text('\n'.join(wrapper) + '\n')
        subprocess.run(['bash', '-n', str(wrapper_path)], check=True)
        with (block_dir / 'registration.json').open('x') as stream:
            json.dump({'pair_id': pair_id, 'layout': idx, 'order': block['order'], 'queue': protocol['queue'], 'wrapper_name': wrapper_path.name, 'wrapper_sha256': hashlib.sha256(wrapper_path.read_bytes()).hexdigest(), 'launcher_commit': commit, 'runtime_commit': rev}, stream, indent=2)
        pending.append(wrapper_path)
    with (args.output / 'wave_registration.json').open('x') as stream:
        json.dump({'split': 'HELD_OUT' if held_out else 'DEV tuning', 'protocol': protocol, 'launcher_commit': commit, 'runtime_commit': rev, 'blocks': len(pending), 'episodes': len(jobs), 'queue': protocol['queue'], 'scope': 'same-device randomized physical-reset blocks; exact input endpoint separate; no retrospective pairing'}, stream, indent=2)
    # All registration files exist before the first queue submission.
    for path in pending:
        destination = ROOT / 'lead_jobq' / protocol['queue'] / ('held_agent_dojo_' + run_tag if args.hold_all else 'pending')
        destination.mkdir(exist_ok=True)
        dest = destination / path.name
        temp = path.with_suffix('.queue')
        shutil.copyfile(path, temp)
        os.link(temp, dest)
    print(json.dumps({'output': str(args.output), 'blocks_queued': 0 if args.hold_all else len(pending), 'blocks_held': len(pending) if args.hold_all else 0, 'episodes': len(jobs), 'runtime': rev, 'queue': protocol['queue']}))


if __name__ == '__main__':
    main()
