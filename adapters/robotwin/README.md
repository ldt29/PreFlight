# RoboTwin Adapter (Frozen LingBot-VLA + Qwen3-VL-4B + G2 Waypoint Conditioning)

This directory contains the frozen RoboTwin PreFlight adapter (paper profile `8dccc41`), pairing **LingBot-VLA** (end-effector action space) with **local RGB-only Qwen3-VL-4B + SAM2 grounding** and **G2 masked waypoint conditioning**.

## Key Modules

- `object_part_service.py` — HTTP grounding service hosting frozen `Qwen3-VL-4B-Instruct` and SAM2 automatic mask proposals (`/object_part`).
- `object_part_live.py` — Main RoboTwin episode runner coordinating grounding requests, phase/trust-region checks, and G2 waypoint conditioning.
- `guide_conditioning.py` — Masked waypoint conditioning (`X_s <- (1 - B) * X_s + B * (alpha_s * R + sigma_s * eps)`) and trust-region admission.
- `isolated_lingbot.py` / `lingbot_geometry.py` — Frozen LingBot-VLA inference wrapper and end-effector geometry helpers.
- `table_plane_localizer.py` / `tools3d.py` — RGB-only perception and table-plane localization helpers.

## Usage

Set the paths to your local RoboTwin 2.0 assets, LingBot-VLA checkpoint, and Qwen3-VL-4B checkpoint, then run:

```bash
export ROBOTWIN_SRC=/path/to/RoboTwin
export ROBOTWIN_ASSETS=/path/to/RoboTwin/assets
export LINGBOT_CKPT=/path/to/LingBot-VLA-RoboTwin-EEF-ckpt1500
export QWEN_CKPT=/path/to/Qwen3-VL-4B-Instruct
export TOOLS3D_ROOT=/path/to/models_3d   # contains sam2/ and checkpoints

bash adapters/robotwin/run_episode.sh grab_roller 0 ./runs/twin_grab_roller_0
```
