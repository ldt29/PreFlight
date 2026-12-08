"""Frozen v1.5 launch wiring only; no reset selection, policy import or release.

The generic four-arm registrar validates this bundle before reading layouts.
Its actor and data remain separately subject to the existing freeze/exposure
gates. A bundle is provenance, not an effectiveness or freshness certificate.
"""
import hashlib
import json
from pathlib import Path
import shlex
import subprocess

FLAGS = ('MG_AGENT_V15', 'MG_AGENT_V14', 'MG_G1_POINT')
SOURCES = ('pi05_agent_main_dev_server.py', 'pi05_live_adapter.py',
           'pi05_v15_adapter.py', 'pi05_v15_marks.py', 'pi05_v15_tool_live.py',
           'pi05_v15_tools.py', 'pi05_v15_tool_loop.py', 'pi05_point_tool.py')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dependency_tree(ref):
    root = Path(ref['root'])
    if not root.is_absolute() or not ref.get('files'):
        raise ValueError('nonempty frozen dependency tree required')
    for name, digest in ref['files'].items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('relative dependency filename required')
        path = root / relative
        if not path.resolve().is_relative_to(root.resolve()) or sha(path) != digest:
            raise ValueError('frozen dependency changed: ' + name)
    return str(root)


def load(freeze, runtime_env):
    """Return None for legacy launches; reject partial/changed v1.5 bundles."""
    active = any(runtime_env.get(k) == '1' for k in FLAGS)
    if not active:
        if freeze.get('v15_runtime_bundle') is not None or freeze.get('design') == 'v1.5':
            raise ValueError('v1.5 bundle requires all v1.5 launch flags')
        return None
    if not all(runtime_env.get(k) == '1' for k in FLAGS):
        raise ValueError('all three v1.5 launch flags required')
    required = ('MG_AGENT_RGBD', 'MG_APPROACH_ONLY', 'MG_EXECUTION_STANDOFF',
                'MG_V14_INITIAL_APPROACH', 'MG_V15_GEOMETRY_PRIOR', 'MG_V15_TOOL_USE')
    if not all(runtime_env.get(k) == '1' for k in required):
        raise ValueError('qualified v1.5 RGB-D/phase/tool profile required')
    from pi05_holdout_registration import read_bound
    bundle = read_bound(freeze.get('v15_runtime_bundle'))
    if (bundle.get('kind') != 'dojo_v15_frozen_runtime_bundle_v1'
            or bundle.get('actor_commit') != freeze.get('actor_commit')
            or not set(SOURCES) <= set(bundle.get('source_files', {}))):
        raise ValueError('frozen v1.5 actor/source bundle required')
    public = bundle.get('public_files', {})
    cal = read_bound(public.get('point_calibration'))
    gate = read_bound(public.get('comparison_gate'))
    from pi05_point_target import validate_profile
    target_profile = validate_profile(runtime_env.get('MG_G1_POINT_TARGET_PROFILE','semantic'),
        runtime_env.get('MG_G1_POINT_AXES','xyz'))
    if cal.get('point_cost_temporal','endpoint') != runtime_env.get('MG_G1_POINT_TEMPORAL','endpoint'):
        raise ValueError('frozen point-cost temporal support differs from calibration')
    if cal.get('point_cost_z_weight',1.) != float(runtime_env.get('MG_G1_POINT_Z_WEIGHT','1')):
        raise ValueError('frozen point-cost vertical weight differs from calibration')
    if cal.get('point_target_profile','semantic') != target_profile:
        raise ValueError('frozen point target reference mismatch')
    if (cal.get('selected_fixed_strength') not in (.5, 5., 20., 100., 1000., 10000.)
            or cal.get('cases') != 15 or cal.get('cost_mode') != 'absolute'
            or cal.get('environment_actions') != 0
            or cal.get('mechanics') != 'v14_clean_late_adaptive'
            or cal.get('point_cost_axes', 'xyz') != runtime_env.get('MG_G1_POINT_AXES', 'xyz')
            or cal.get('point_cost_horizon', 16) != int(runtime_env.get('MG_G1_COST_HORIZON', '16'))
            or gate.get('comparison_enabled') is not False
            or gate.get('gate_state') != 'fail' or 'rows' in gate):
        raise ValueError('frozen v1.5 guidance configuration differs')
    profile = cal.get('native_autotune_profile')
    if profile is not None:
        from pi05_native_autotune import profile_env
        expected = profile_env(profile['cache_path'], profile['cache_sha256'])
        if any(runtime_env.get(k) != v for k, v in expected.items()):
            raise ValueError('frozen native cache/configuration mismatch')
    elif any(k in runtime_env for k in ('MG_NATIVE_AUTOTUNE_CACHE_PATH', 'MG_NATIVE_AUTOTUNE_CACHE_SHA256')):
        raise ValueError('unexpected cached runtime without calibration')
    result = dict(bundle)
    result['sam_root'] = dependency_tree(bundle['sam_dependencies'])
    result['tool_root'] = dependency_tree(bundle['tool_dependencies'])
    result['bound_reference'] = freeze['v15_runtime_bundle']
    return result


def verify_source(bundle, source):
    for name, digest in bundle['source_files'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts or sha(Path(source) / path) != digest:
            raise ValueError('frozen v1.5 actor source changed: ' + name)


def verify_git_source(bundle, repo, revision):
    """Check committed actor bytes before the first evaluation-layout read."""
    for name, digest in bundle['source_files'].items():
        path = Path(name)
        if path.is_absolute() or '..' in path.parts:
            raise ValueError('relative actor source filename required')
        raw = subprocess.check_output(['git', 'show', revision + ':' + name], cwd=repo)
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError('frozen committed v1.5 source differs: ' + name)


def decorate(script, bundle, ports):
    """Apply the same SAM/Codex/config exports as the proven DEV registrar."""
    if not isinstance(ports, dict) or type(ports.get('ground')) is not int:
        raise ValueError('registered v1.5 service ports required')
    if not all(('export ' + k + '=1\n') in script for k in FLAGS):
        raise ValueError('missing frozen v1.5 launch flags')
    q = lambda value: shlex.quote(str(value))
    public = bundle['public_files']
    exports = 'export MG_V15_SAM_URL=http://127.0.0.1:' + str(ports['ground']) + '\n'
    for name, path_key, hash_key in (
        ('point_calibration', 'MG_POINT_CALIBRATION_PATH', 'MG_POINT_CALIBRATION_SHA256'),
        ('comparison_gate', 'MG_COMPARISON_GATE_PATH', 'MG_COMPARISON_GATE_SHA256'),
    ):
        exports += 'export ' + path_key + '=' + q(public[name]['path']) + '\n'
        exports += 'export ' + hash_key + '=' + q(public[name]['sha256']) + '\n'
    exports += 'export MG_V15_TOOL_DEPENDENCIES=' + q(bundle['tool_root']) + '\n'
    old = 'setsid env CUDA_VISIBLE_DEVICES="$POLICY_GPU,$QWEN_GPU" "$B/miniforge3/envs/starvla_dojo_v3/bin/python" -u "$W/terra_bell_grounding_split.py" --checkpoint "$B/eth_20261102/checkpoints/Qwen3-VL-4B-Instruct" --port "$GROUND_PORT"'
    new = 'setsid env CUDA_VISIBLE_DEVICES="$QWEN_GPU" PYTHONPATH=' + q(bundle['sam_root']) + ':"$PYTHONPATH" "$B/miniforge3/envs/starvla_dojo_v3/bin/python" -u "$W/pi05_v15_sam.py" --port "$GROUND_PORT"'
    if script.count(old) != 1 or script.count('export MG_REVIEW_BACKEND=openai_api_fallback') != 1:
        raise ValueError('v1.5 frozen service/backend template changed')
    return script.replace('ulimit -c 0\n', 'ulimit -c 0\n' + exports, 1).replace(old, new).replace(
        'export MG_REVIEW_BACKEND=openai_api_fallback', 'export MG_REVIEW_BACKEND=codex')
