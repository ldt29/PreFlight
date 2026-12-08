#!/usr/bin/env bash
set -Eeuo pipefail

# Parameterized RoboDojo PreFlight launcher (pi_0.5 + SAM2 + calibrated RGB-D + flow cost guidance)
# Usage: bash adapters/robodojo/run_episode.sh <task> <layout> <seed> <output_dir> [mode=observation_guidance]

TASK="${1:?usage: $0 <task> <layout> <seed> <output_dir> [mode]}"
LAYOUT="${2:?usage: $0 <task> <layout> <seed> <output_dir> [mode]}"
SEED="${3:?usage: $0 <task> <layout> <seed> <output_dir> [mode]}"
OUT="${4:?usage: $0 <task> <layout> <seed> <output_dir> [mode]}"
MODE="${5:-observation_guidance}"

ADAPTER_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
REPO_ROOT="$(cd -- "$ADAPTER_DIR/../.." && pwd)"

: "${ROBODOJO_ROOT:?Set ROBODOJO_ROOT to your RoboDojo repository root}"
: "${OPENPI_ROOT:?Set OPENPI_ROOT to your OpenPI repository root}"
: "${PI05_CKPT:?Set PI05_CKPT to the frozen pi_0.5 ARX-X5 checkpoint directory}"

PYTHON_OPENPI="${PYTHON_OPENPI:-$OPENPI_ROOT/.venv/bin/python}"
PYTHON_SIM="${PYTHON_SIM:-python3}"
PYTHON_SAM="${PYTHON_SAM:-python3}"
POLICY_GPU="${POLICY_GPU:-0}"
SIM_GPU="${SIM_GPU:-0}"
SAM_GPU="${SAM_GPU:-0}"
SAM_PORT="${SAM_PORT:-39010}"
POLICY_PORT="${POLICY_PORT:-39012}"

mkdir -p "$OUT"

export PYTHONPATH="$REPO_ROOT:$ADAPTER_DIR:$ADAPTER_DIR/terra_vendor:$ADAPTER_DIR/agp_plan_bridge:$OPENPI_ROOT/src:$ROBODOJO_ROOT:$ROBODOJO_ROOT/XPolicyLab:${PYTHONPATH:-}"
export MG_URDF="${MG_URDF:-$ROBODOJO_ROOT/Assets/Robots/x5/X5A.urdf}"
export MG_MODE="$MODE"
export MG_DEV_LAYOUT="$LAYOUT"
export MG_HORIZON="${MG_HORIZON:-16}"
export MG_SEED="${MG_SEED:-4207}"
export MG_RUNTIME_OUT="$OUT/runtime_$MODE"
export MG_FULL_OUT="$OUT/full_$MODE"
export MG_V15_SAM_URL="http://127.0.0.1:$SAM_PORT"
export MG_GROUND_URL="http://127.0.0.1:$SAM_PORT"
export MG_AGENT_RGBD=1 MG_AGENT_V14=1 MG_AGENT_V15=1 MG_APPROACH_ONLY=1
export MG_EXECUTION_STANDOFF=1 MG_G1_POINT=1 MG_G1_POINT_TEMPORAL=prefix_mean
export MG_G1_POINT_Z_WEIGHT=0.1 MG_INDEXED_NOMINATION=1 MG_DYNAMIC_ROLES=1
export MG_PUBLIC_ROBOT_TRACE=1 MG_SOURCE_CANDIDATE_PRIOR=1
export MG_STAND_OFF_M=0.02 MG_TRACKING_MARGIN_M=0.007
export MG_V14_INITIAL_APPROACH=1 MG_V15_GEOMETRY_PRIOR=1 MG_V15_TOOL_USE=1
export MG_REVIEW_BACKEND="${MG_REVIEW_BACKEND:-openai_api}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export OMNI_KIT_ACCEPT_EULA=YES

SAM_PID=""
SERVER_PID=""
cleanup() {
  [ -n "$SERVER_PID" ] && kill "$SERVER_PID" 2>/dev/null || true
  [ -n "$SAM_PID" ] && kill "$SAM_PID" 2>/dev/null || true
}
trap cleanup EXIT

if [ "$MODE" != "baseline" ]; then
  CUDA_VISIBLE_DEVICES="$SAM_GPU" "$PYTHON_SAM" -u "$ADAPTER_DIR/pi05_v15_sam.py" \
    --port "$SAM_PORT" > "$OUT/sam_service.log" 2>&1 &
  SAM_PID=$!
fi

CUDA_VISIBLE_DEVICES="$POLICY_GPU" "$PYTHON_OPENPI" -u "$ADAPTER_DIR/pi05_agent_main_dev_server.py" \
  --config_path "$ROBODOJO_ROOT/XPolicyLab/policy/Pi_05/deploy.yml" \
  --overrides port="$POLICY_PORT" host=localhost bench_name=RoboDojo task_name="$TASK" \
    ckpt_name="$PI05_CKPT" env_cfg_type=arx_x5 seed="$SEED" \
    policy_name=Pi_05 action_type=joint action_dim=14 > "$OUT/policy_server.log" 2>&1 &
SERVER_PID=$!

"$PYTHON_SIM" - "$SERVER_PID" "$POLICY_PORT" <<'PY'
import os, socket, sys, time
pid, port = int(sys.argv[1]), int(sys.argv[2])
for _ in range(600):
    os.kill(pid, 0)
    try:
        with socket.create_connection(("127.0.0.1", port), 1):
            break
    except OSError:
        time.sleep(1)
else:
    raise SystemExit("Policy server startup timeout")
PY

cd "$ROBODOJO_ROOT"
CUDA_VISIBLE_DEVICES="$SIM_GPU" "$PYTHON_SIM" -u "$ADAPTER_DIR/pi05_agent_main_dev_client.py" \
  --task_name "$TASK" \
  --env_cfg_type arx_x5 \
  --num_envs 1 \
  --enable_cameras \
  --device_id "$SIM_GPU" \
  --policy_name Pi_05 \
  --port "$POLICY_PORT" \
  --protocol ws \
  --seed "$SEED" \
  --host localhost \
  --headless > "$OUT/client.log" 2>&1
