#!/usr/bin/env bash
set -Eeuo pipefail

# Parameterized RoboCasa365 PreFlight V01 launcher (XR1 + SAM surface proposals + point-cost guidance)
# Usage: bash adapters/robocasa365/run_episode.sh <task> <seed> <arm> <output_dir> [strength=2.0] [sam_device=cpu]

TASK="${1:?usage: $0 <task> <seed> <arm> <output_dir> [strength] [sam_device]}"
SEED="${2:?usage: $0 <task> <seed> <arm> <output_dir> [strength] [sam_device]}"
ARM="${3:?usage: $0 <task> <seed> <arm> <output_dir> [strength] [sam_device]}"
OUT="${4:?usage: $0 <task> <seed> <arm> <output_dir> [strength] [sam_device]}"
STRENGTH="${5:-2.0}"
SAM_DEVICE="${6:-cpu}"

ADAPTER_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(cd -- "$ADAPTER_DIR/../.." && pwd)"

: "${XR1_CKPT:?Set XR1_CKPT to the frozen Xiaomi-Robotics-1 RoboCasa365 checkpoint directory}"

PYTHON_BIN="${PYTHON_BIN:-python3}"
GPU_ID="${GPU_ID:-0}"
PORT="${PORT:-32630}"
REVIEW_MODEL="${REVIEW_MODEL:-gpt-4.1}"

mkdir -p "$OUT"

export PYTHONPATH="$REPO_ROOT:$ADAPTER_DIR:$ADAPTER_DIR/runtime:$ADAPTER_DIR/guide:$ADAPTER_DIR/deploy:$ADAPTER_DIR/eval_utils:${XR1_REPO:-}:${PYTHONPATH:-}"
export MG_XR1_GUIDE_LIBRARY_PATH="$ADAPTER_DIR/guide"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MUJOCO_EGL_DEVICE_ID="$GPU_ID"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONHASHSEED=0
export LATENCY_SAM_TRACE="$OUT/sam_timing.jsonl"

"$PYTHON_BIN" -u "$ADAPTER_DIR/device_bootstrap.py" \
  --script "$ADAPTER_DIR/runtime/xr1_waypoint_server.py" -- \
  --model "$XR1_CKPT" \
  --host 127.0.0.1 \
  --port "$PORT" \
  --attn-implementation eager > "$OUT/server.log" 2>&1 &
SERVER_PID=$!
trap 'kill "$SERVER_PID" 2>/dev/null || true' EXIT

"$PYTHON_BIN" - "$SERVER_PID" "$PORT" <<'PY'
import os, socket, sys, time
pid, port = int(sys.argv[1]), int(sys.argv[2])
for _ in range(300):
    os.kill(pid, 0)
    try:
        with socket.create_connection(("127.0.0.1", port), 1):
            break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit("XR1 server startup timeout")
PY

"$PYTHON_BIN" -u "$ADAPTER_DIR/episode.py" \
  --output "$OUT/episode" \
  --model "$XR1_CKPT" \
  --port "$PORT" \
  --task "$TASK" \
  --seed "$SEED" \
  --arm "$ARM" \
  --strength "$STRENGTH" \
  --segmentation-device "$SAM_DEVICE" \
  --review-model "$REVIEW_MODEL" \
  --profile "${RENDERER_PROFILE:-$ADAPTER_DIR/renderer_profile.json}" > "$OUT/client.log" 2>&1
