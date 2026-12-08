# RoboDojo Adapter (Frozen $\pi_{0.5}$ + SAM2 + Calibrated RGB-D + Spatial-Cost Flow Guidance)

This directory contains the frozen RoboDojo PreFlight adapter (paper profile `d087fd9`), pairing **$\pi_{0.5}$** (14-DoF dual-arm ARX-X5 joint actions) with **SAM2.1 region proposals**, **calibrated RGB-D lifting**, and **spatial-cost gradient guidance through differentiable forward kinematics**.

## Key Modules

- `pi05_flow_guidance.py` — Core bounded flow-step gradient primitive (`guided_step` with stop-gradient velocity).
- `pi05_guided_sampler.py` — JAX flow-matching sampler (`sample_actions_guided`) integrating `guided_step` into frozen OpenPI $\pi_{0.5}$.
- `pi05_x5_fk.py` / `dojo_fk.py` — Differentiable ARX-X5 forward kinematics in the selected arm's base frame.
- `pi05_v15_sam.py` — Local SAM2.1-Hiera-Large automatic region proposal HTTP service.
- `pi05_v15_adapter.py` / `pi05_point_tool.py` / `pi05_execution_binding.py` — Observation-guidance adapter, calibrated RGB-D lifting, approach-only stand-off gate, and execution binding.
- `pi05_agent_main_dev_server.py` / `pi05_agent_main_dev_client.py` — Policy WebSocket server and RoboDojo Isaac Lab evaluation client.
- `agp_plan_bridge/` — Optional trajectory planner client and flow cost adapter.
- `cf_vendor/` & `terra_vendor/` — Constrained VLM reviewer backends and schema validation.

## Usage

```bash
export ROBODOJO_ROOT=/path/to/RoboDojo
export OPENPI_ROOT=/path/to/openpi
export PI05_CKPT=/path/to/RoboDojo-sim-arx_x5-joint-0/59999
export SAM2_ROOT=/path/to/sam2
export SAM2_CHECKPOINT=/path/to/sam2.1_hiera_large.pt
export OPENAI_API_KEY=...        # or configure MG_REVIEW_BACKEND=codex and MG_CODEX=/path/to/codex

bash adapters/robodojo/run_episode.sh build_tower 0 0 ./runs/dojo_build_tower_0
```
