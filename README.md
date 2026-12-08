# PreFlight: Agent Review and Inference-Time Guidance for Frozen Vision-Language-Action Policies

**PreFlight** is a training-free interface that connects an agent's tool-grounded spatial decisions to frozen Vision-Language-Action (VLA) action sampling. At each policy query, PreFlight separates:

1. **Review & Grounding** — an agent inspects public camera observations (and optional segmentation/RGB-D tools) to select a target object/part, task phase, and scoped spatial reference $d_t = (z_t, p_t, r_t, \mathcal{H}_t, m_t, \lambda_t)$.
2. **Inference-Time Guidance** — a policy-specific adapter conditions the frozen VLA's generative action sampler via either **spatial-cost gradient guidance** through a differentiable decoder / forward kinematics or **waypoint conditioning** over masked action entries, while keeping policy weights $\theta$ strictly frozen.
3. **Selective Execution & Trace Logging** — the host validates frame, units, arm, phase, finite values, and displacement bounds before executing a short action prefix $K_t \le H$, falling back to the native continuation $A_t^0$ whenever guidance is bypassed or rejected, and logging review decisions separately from changed consumed commands.

---

## Repository Structure

```text
PreFlight/
├── preflight/
│   ├── __init__.py                     # Public core exports
│   └── core.py                         # Typed interface: Candidate, Observation, Decision, Memory, validate(), Adapter, select_sampling()
├── adapters/
│   ├── robotwin/                       # Frozen LingBot-VLA + Qwen3-VL-4B RGB-only grounding + G2 waypoint conditioning
│   │   ├── README.md
│   │   ├── run_episode.sh
│   │   ├── object_part_live.py         # Main RoboTwin episode runner & phase/scope gate
│   │   ├── object_part_service.py      # Local Qwen3-VL-4B + SAM2 visual grounding HTTP service
│   │   ├── guide_conditioning.py       # G2 waypoint conditioning in normalized action space
│   │   ├── isolated_lingbot.py         # Frozen LingBot-VLA sampler wrapper
│   │   └── ...
│   ├── robodojo/                       # Frozen pi_0.5 + SAM2 + calibrated RGB-D + flow spatial-cost guidance through FK
│   │   ├── README.md
│   │   ├── run_episode.sh
│   │   ├── pi05_flow_guidance.py       # Bounded flow-step gradient guidance (stop-gradient velocity)
│   │   ├── pi05_guided_sampler.py      # JAX flow-matching guided sampler for frozen pi_0.5
│   │   ├── pi05_x5_fk.py / dojo_fk.py  # Differentiable ARX-X5 forward kinematics
│   │   ├── pi05_agent_main_dev_server.py
│   │   ├── pi05_agent_main_dev_client.py
│   │   ├── pi05_v15_sam.py             # SAM2.1 automatic region proposal service
│   │   ├── pi05_v15_adapter.py         # Observation-guidance adapter & RGB-D lifting
│   │   ├── pi05_point_tool.py          # Point-cost conditioning & execution binding
│   │   ├── agp_plan_bridge/            # Optional trajectory planner bridge & flow cost adapter
│   │   ├── cf_vendor/                  # Constrained CLI reviewer backend & JSON schema
│   │   └── terra_vendor/               # Multi-turn localiser session wrapper
│   └── robocasa365/                    # Frozen XR1 + V01 surface references + point-cost guidance + deterministic reset
│       ├── README.md
│       ├── run_episode.sh
│       ├── episode.py                  # V01 entry wrapper (deterministic counter reset + timed SAM)
│       ├── frozen_composite_episode.py # Main RoboCasa365 paired evaluation harness
│       ├── surface_proposals.py        # Depth-slab 4-connected surface proposal generator
│       ├── latency_sam.py              # Timed SAM proposal wrapper
│       ├── reset_infrastructure.py     # Deterministic counter reset region ordering fix
│       ├── runtime/                    # xr1_waypoint_server.py, xr1_v15_point_agent.py, planner.py, ...
│       ├── guide/                      # XR1 point-cost / waypoint guidance library (guided_xr1.py, xr1_ee_decoder.py, ...)
│       ├── deploy/                     # XR1 socket client/server wrappers
│       └── eval_utils/                 # Initial observation digest & evaluation utilities
├── docs/
│   └── ARCHITECTURE.md                 # Interface contract, equation-to-code map, and safety/audit invariants
├── tests/
│   ├── test_core.py                    # Unit tests for preflight/core.py
│   ├── test_dojo_core_zero.py          # Zero-strength identity & RNG preservation tests for RoboDojo
│   ├── test_pi05_x5_fk.py              # Differentiable ARX-X5 FK tests
│   └── test_xr1_guide/                 # Unit tests for XR1 guidance primitives
├── pyproject.toml
└── LICENSE
```

---

## Evaluated Benchmark Adapters

| Benchmark | Frozen VLA | Action Space | Spatial Grounding | Guidance Mechanism | Profile Scope |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **RoboTwin** | LingBot-VLA | End-effector | Local Qwen3-VL-4B + SAM2 (RGB-only) | G2 waypoint conditioning (`guide_conditioning.py`) | RGB-only suite (`8dccc41`) |
| **RoboDojo** | $\pi_{0.5}$ | Dual-arm joint (ARX-X5) | SAM2.1 regions + calibrated RGB-D | Spatial-cost flow guidance through decoder & FK (`pi05_flow_guidance.py`, `pi05_guided_sampler.py`) | Observation guidance (`d087fd9`); image history, no candidate/ledger exposed |
| **RoboCasa365** | Xiaomi-Robotics-1 (XR1) | Mobile manipulation (OSC EE) | SAM + depth-slab surface proposals (`surface_proposals.py`) | Native point-cost adapter (`guided_xr1.py`, `xr1_waypoint_server.py`) | V01 surface reference + deterministic counter-region reset |

### Equation-to-Code Map

- **Common review & admission contract** (Paper Sec. 3.1, 3.4, Alg. 1): [`preflight/core.py`](preflight/core.py) (`Candidate`, `Observation`, `Decision`, `Memory`, `validate`, `Adapter.apply`, `select_sampling`).
- **RGB-D lifting & surface grounding** (Eq. 3): [`adapters/robodojo/pi05_depth_geometry.py`](adapters/robodojo/pi05_depth_geometry.py), [`adapters/robodojo/pi05_point_tool.py`](adapters/robodojo/pi05_point_tool.py), [`adapters/robocasa365/surface_proposals.py`](adapters/robocasa365/surface_proposals.py), [`adapters/robocasa365/runtime/xr1_rgbd_keypoint.py`](adapters/robocasa365/runtime/xr1_rgbd_keypoint.py).
- **Spatial-cost flow guidance with stop-gradient velocity** (Eq. 4–6): [`adapters/robodojo/pi05_flow_guidance.py`](adapters/robodojo/pi05_flow_guidance.py), [`adapters/robodojo/pi05_guided_sampler.py`](adapters/robodojo/pi05_guided_sampler.py), [`adapters/robodojo/pi05_x5_fk.py`](adapters/robodojo/pi05_x5_fk.py), [`adapters/robocasa365/guide/guided_xr1.py`](adapters/robocasa365/guide/guided_xr1.py), [`adapters/robocasa365/guide/xr1_ee_decoder.py`](adapters/robocasa365/guide/xr1_ee_decoder.py).
- **Masked waypoint conditioning** (Eq. 7): [`adapters/robotwin/guide_conditioning.py`](adapters/robotwin/guide_conditioning.py), [`adapters/robocasa365/guide/g2_waypoint.py`](adapters/robocasa365/guide/g2_waypoint.py).

---

## Audited Paired Evaluation Summary

Across three manipulation benchmarks, paired evaluations compare the same frozen VLA checkpoint with and without the corresponding PreFlight adapter (keeping each benchmark's native evaluator and horizon):

| Benchmark | Valid Pairs | PreFlight Successes | Native VLA Successes | Paired W / L / T | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **RoboTwin** (50 tasks, Randomized) | 125 | 63 | 62 | 3 / 2 / 120 | +25 replacement pairs: 15 vs. 15 (all ties) |
| **RoboDojo** (54 configs, 5 groups) | 161 | 19 | 15 | 10 / 6 / 145 | Precision group: 4 vs. 0; 1 unstable pair unscored |
| **RoboCasa365** (32 Composite tasks, V01) | 96 | 31 | 30 | 9 / 8 / 79 | Repeated V01 (5 rounds, 428 pairs): 153 vs. 149 (+0.93 pp, 95% CI [-3.29, +5.25] pp) |

As analyzed in the paper, single-round net differences fall within baseline native rerun variability (five Casa native reruns give pairwise net differences from -10 to +6, SD ~4.5 successes), while resampling diagnostics on native-failure states reveal substantial oracle headroom (e.g., 62.5% hindsight best-of-six on 16 Casa failure states vs. 29.2% single-sample mean).

---

## Installation & Testing

### Core Package & Unit Tests

```bash
pip install -e ".[dev]"
pytest
```

The unit tests verify:
- Core typed contracts, fail-closed admission rules, zero-strength identity, and RNG preservation (`tests/test_core.py`).
- RoboDojo zero-strength sampler bypass (`tests/test_dojo_core_zero.py`) and differentiable ARX-X5 forward kinematics (`tests/test_pi05_x5_fk.py`).
- XR1 guidance primitives, OSC calibration, waypoint masking, and EE decoding (`tests/test_xr1_guide/`).

### Benchmark Environments

Each benchmark adapter plugs into its corresponding upstream simulator and frozen VLA runtime (not vendored here):

- **RoboTwin**: Requires [RoboTwin 2.0](https://github.com/TianxingChen/RoboTwin), LingBot-VLA EEF checkpoint, SAM2, and Qwen3-VL-4B-Instruct. See [`adapters/robotwin/README.md`](adapters/robotwin/README.md).
- **RoboDojo**: Requires RoboDojo (Isaac Lab + XPolicyLab), OpenPI ($\pi_{0.5}$ ARX-X5 checkpoint), SAM2.1-Hiera-Large, and a VLM reviewer backend (OpenAI-compatible API or constrained Codex CLI). See [`adapters/robodojo/README.md`](adapters/robodojo/README.md).
- **RoboCasa365**: Requires RoboCasa365 (MuJoCo / Gymnasium), Xiaomi-Robotics-1 (XR1) RoboCasa365 checkpoint, SAM (`facebook/sam-vit-base`), and a reviewer backend. See [`adapters/robocasa365/README.md`](adapters/robocasa365/README.md).

---

## License

This repository is released under the [MIT License](LICENSE). Individual upstream model/benchmark wrappers retain their original copyright notices where present.
