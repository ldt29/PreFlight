"""Host configuration only; same reviewer logic across all RoboCasa tasks."""
import os
import shutil
from pathlib import Path


def configure(module):
    default_bin = shutil.which('codex') or str(module.CODEX)
    binary = Path(os.environ.get('MG_XR1_CODEX_BINARY', default_bin))
    env_override = os.environ.get('MG_XR1_CODEX_ENV', '').strip()
    environment = Path(env_override) if env_override else module.CODEX_ENV
    if not binary.is_file():
        raise RuntimeError('configured reviewer CLI binary unavailable on this host')
    if str(environment) and not environment.is_file():
        raise RuntimeError('configured reviewer environment script unavailable on this host')
    module.CODEX = binary
    module.CODEX_ENV = environment
