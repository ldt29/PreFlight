#!/usr/bin/env bash
set -Eeuo pipefail

# Parameterized RoboTwin PreFlight launcher (LingBot-VLA + Qwen3-VL-4B + G2 waypoint conditioning)
# Usage: bash adapters/robotwin/run_episode.sh <task> <seed> <output_dir> [mode=G2]

TASK="${1:?usage: $0 <task> <seed> <output_dir> [mode]}"
SEED="${2:?usage: $0 <task> <seed> <output_dir> [mode]}"
OUT="${3:?usage: $0 <task> <seed> <output_dir> [mode]}"
MODE="${4:-G2}"

ADAPTER_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(cd -- "$ADAPTER_DIR/../.." && pwd)"

: "${ROBOTWIN_SRC:?Set ROBOTWIN_SRC to your RoboTwin source directory}"
: "${ROBOTWIN_ASSETS:?Set ROBOTWIN_ASSETS to your RoboTwin assets directory}"
: "${LINGBOT_CKPT:?Set LINGBOT_CKPT to the frozen LingBot-VLA checkpoint directory}"
: "${QWEN_CKPT:?Set QWEN_CKPT to the frozen Qwen3-VL-4B-Instruct checkpoint directory}"

PYTHON_POLICY="${PYTHON_POLICY:-python3}"
PYTHON_GROUND="${PYTHON_GROUND:-$PYTHON_POLICY}"
POLICY_GPU="${POLICY_GPU:-0}"
GROUND_GPU="${GROUND_GPU:-0}"
GROUND_PORT="${GROUND_PORT:-59391}"

mkdir -p "$OUT"

export PYTHONPATH="$REPO_ROOT:$ADAPTER_DIR:$ROBOTWIN_SRC:${PYTHONPATH:-}"
export QWEN25_PATH="${QWEN25_PATH:-$LINGBOT_CKPT/qwen_base}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2

CUDA_VISIBLE_DEVICES="$GROUND_GPU" "$PYTHON_GROUND" -u "$ADAPTER_DIR/object_part_service.py" \
  --checkpoint "$QWEN_CKPT" \
  --port "$GROUND_PORT" > "$OUT/ground_service.log" 2>&1 &
SERVICE_PID=$!
trap 'kill "$SERVICE_PID" 2>/dev/null || true' EXIT

"$PYTHON_POLICY" - "$SERVICE_PID" "$GROUND_PORT" <<'PY'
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
    raise SystemExit("Grounding service startup timeout")
PY

CUDA_VISIBLE_DEVICES="$POLICY_GPU" "$PYTHON_POLICY" -u "$ADAPTER_DIR/object_part_live.py" \
  --smooth-prefix \
  --execution-chunk 30 \
  --task "$TASK" \
  --seed "$SEED" \
  --mode "$MODE" \
  --split dev \
  --assets "$ROBOTWIN_ASSETS" \
  --model "$LINGBOT_CKPT" \
  --output "$OUT/episode" \
  --ground-url "http://127.0.0.1:$GROUND_PORT"
