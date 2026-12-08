"""Optional, hash-bound XLA kernel choices for a newly registered native profile.

No policy, perception, sampler or JAX import belongs here. Configuration must
precede JAX initialization in the policy server. The disabled path is a no-op.
"""
import hashlib
import json
from importlib import metadata
import os
from pathlib import Path
import re
import shlex
import sys

PATH_KEY = 'MG_NATIVE_AUTOTUNE_CACHE_PATH'
HASH_KEY = 'MG_NATIVE_AUTOTUNE_CACHE_SHA256'
EXPECTED_JAXLIB = '0.5.3'


def profile_env(cache_path, digest):
    path = str(cache_path)
    if (not Path(path).is_absolute() or any(c.isspace() for c in path)
            or '\x00' in path or not re.fullmatch('[0-9a-f]{64}', digest or '')):
        raise ValueError('absolute whitespace-free cache path and SHA256 required')
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
        raise ValueError('registered native autotune cache changed')
    return {PATH_KEY: path, HASH_KEY: digest}


def configure(env=None, loaded_modules=None):
    env = os.environ if env is None else env
    loaded_modules = sys.modules if loaded_modules is None else loaded_modules
    path, digest = env.get(PATH_KEY), env.get(HASH_KEY)
    if path is None and digest is None:
        return None
    profile_env(path or '', digest)
    if any(name == 'jax' or name.startswith('jax.') or name == 'jaxlib'
           or name.startswith('jaxlib.') for name in loaded_modules):
        raise RuntimeError('native autotune profile must precede JAX import')
    version = metadata.version('jaxlib')
    if version != EXPECTED_JAXLIB:
        raise ValueError('native cache requires qualified jaxlib ' + EXPECTED_JAXLIB)
    base = env.get('XLA_FLAGS', '')
    for flag in shlex.split(base):
        if any(name in flag for name in ('autotune_results', 'autotune_cache',
                                        'autotune_level', 'deterministic_ops')):
            raise ValueError('conflicting or unqualified native numerical flags')
    if base.strip():
        raise ValueError('native cache was qualified with empty base XLA_FLAGS')
    flags = (base + ' --xla_gpu_load_autotune_results_from=' + path
             + ' --xla_gpu_require_complete_aot_autotune_results=true').strip()
    env['XLA_FLAGS'] = flags
    return dict(profile='Dojo_native_autotune_cache_v1', cache_path=path,
                cache_sha256=digest, jaxlib_version=version,
                strict_complete_aot=True, base_flags=base, effective_flags=flags,
                model_weights_or_precision_changed=False)


def audit_AA_profile(parent):
    """Bind every completed native server to its registered cache, or no cache."""
    parent = Path(parent)
    protocol = json.loads((parent/'protocol.json').read_text())
    rows = []
    digests = set()
    prefix = 'MEMGUIDE_NATIVE_AUTOTUNE_PROFILE '
    for block in protocol['blocks']:
        for label, ref in block['children'].items():
            wave = Path(ref['wave'])
            env = json.loads((wave/'protocol.json').read_text())['runtime_env']
            path, digest = env.get(PATH_KEY), env.get(HASH_KEY)
            log = wave/'jobs'/str(block['layout'])/'baseline/server_baseline.log'
            receipts = [json.loads(line[len(prefix):]) for line in log.read_text().splitlines()
                        if line.startswith(prefix)]
            if path is None and digest is None:
                if receipts:
                    raise ValueError('unregistered native cache activation')
                digests.add(None)
            else:
                profile_env(path, digest)
                if len(receipts) != 1:
                    raise ValueError('one actual native cache activation receipt required')
                receipt = receipts[0]
                expected_flags = ('--xla_gpu_load_autotune_results_from=' + path
                                  + ' --xla_gpu_require_complete_aot_autotune_results=true')
                if (receipt.get('cache_path') != path or receipt.get('cache_sha256') != digest
                        or receipt.get('strict_complete_aot') is not True
                        or receipt.get('jaxlib_version') != EXPECTED_JAXLIB
                        or receipt.get('base_flags') != ''
                        or receipt.get('effective_flags') != expected_flags
                        or receipt.get('model_weights_or_precision_changed') is not False):
                    raise ValueError('native cache receipt/configuration mismatch')
                digests.add(digest)
            rows.append(dict(layout=block['layout'], cohort=label,
                             receipt_count=len(receipts), cache_sha256=digest,
                             server_log_sha256=hashlib.sha256(log.read_bytes()).hexdigest()))
    if len(rows) != 20 or len(digests) != 1:
        raise ValueError('all20native A/A servers need the same declared profile')
    digest = next(iter(digests))
    return None if digest is None else dict(cache_sha256=digest, strict_complete_aot=True,
                                            jaxlib_version=EXPECTED_JAXLIB, rows=rows)
