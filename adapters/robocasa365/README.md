# RoboCasa365 Adapter (Frozen XR1 + V01 Surface References + Point-Cost Guidance)

This directory contains the frozen RoboCasa365 PreFlight adapter (paper **V01** profile), pairing **Xiaomi-Robotics-1 (XR1)** with **SAM + metric depth-slab surface proposals**, **native point-cost guidance**, and **deterministic counter-region reset ordering**.

## Key Modules

- `episode.py` & `frozen_composite_episode.py` — Main paired evaluation harness supporting `VLA_only`, `stack_off`, `observation_guidance`, `candidate_no_feedback`, and `candidate_feedback` arms.
- `surface_proposals.py` — Task-blind 1 cm metric depth-slab 4-connected surface proposal extraction from SAM parent masks.
- `latency_sam.py` — Timed SAM proposal wrapper (`facebook/sam-vit-base`).
- `reset_infrastructure.py` — Process-local deterministic counter reset region ordering fix (`dict.fromkeys` replacing non-deterministic `set` ordering).
- `runtime/xr1_waypoint_server.py` — Frozen XR1 inference server with point-cost / waypoint guidance hook.
- `runtime/xr1_v15_point_agent.py` & `runtime/xr1_v14_point_agent.py` — V01 surface-reference review agent, approach stand-off gates, and execution trace logging.
- `guide/` — Differentiable XR1 guidance primitives (`guided_xr1.py`, `xr1_ee_decoder.py`, `xr1_adapter.py`, `g2_waypoint.py`, `guide_conditioning.py`, `agent1_contract.py`, `agent1_runtime.py`).

## Usage

```bash
export XR1_CKPT=/path/to/Xiaomi-Robotics-1-RoboCasa365
export XR1_REPO=/path/to/xr1
export MG_XR1_CODEX_BINARY=/path/to/codex

bash adapters/robocasa365/run_episode.sh PreSoakPan 0 observation_guidance ./runs/casa_presoakpan_0
```
