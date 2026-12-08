# PreFlight Architecture

This document summarizes the shared contract in [`preflight/core.py`](../preflight/core.py) and how each benchmark adapter instantiates it.

## 1. Design Invariants

1. **Frozen VLA Weights**: Policy parameters $\theta$ are never updated. Inference servers enforce `eval()` mode and `requires_grad_(False)` on model parameters.
2. **No Privileged Simulator Leakage**: The core interface accepts only typed public observations (`Observation`), unexecuted candidate summaries/overlays (`Candidate`), and append-only episode records (`Memory`). Environment objects, ground-truth object poses, rewards, and success flags are never passed to the reviewer.
3. **Zero-Strength Identity**: Calling `select_sampling(candidate_actions, strength=0.0, guided_sample)` returns the original native candidate immediately without invoking the guided sampler or consuming sampler RNG.
4. **Fail-Closed Admission**: `validate()` rejects any guidance decision with missing target identity, unresolved conflict, mismatched frame/units, unverified arm selection, unconfirmed grasp during placement, out-of-bounds displacement, or non-finite values, falling back cleanly to native continuation $A_t^0$.
5. **Separated Execution Traces**: Logs explicitly distinguish reviewer API/CLI failures, proposed references, host-accepted references, and actual changed commands consumed by the environment.

## 2. Three-Stage Query Loop

At policy query step $t$:

```text
Observation o_t (RGB / RGB-D / proprioception) + Instruction l
  │
  ├─► Frozen VLA sampler ─► Native action chunk A_t^0 (retained as fallback)
  │
  ├─► Agent Review & Grounding ─► Scoped reference d_t = (z_t, p_t, r_t, H_t, m_t, lambda_t)
  │     ├─ RoboTwin:    Qwen3-VL-4B + SAM2 (RGB-only image grounding)
  │     ├─ RoboDojo:    SAM2.1 proposals + calibrated RGB-D lifting + VLM review
  │     └─ RoboCasa365: SAM + 1cm depth-slab 4-connected surface proposals + VLM review
  │
  ├─► Host Validation & Adapter Conditioning (only if enabled & valid)
  │     ├─ Waypoint conditioning (RoboTwin / G2):
  │     │    X_s <- (1 - B_t) * X_s + B_t * (alpha_s * R_t + sigma_s * eps_t)
  │     └─ Spatial-cost flow guidance (RoboDojo / RoboCasa365):
  │          A_hat_s = X_s - s * sg[v_theta(X_s, s, o_t, l)]
  │          X_{s-ds} = X_s - ds * [v_theta + lambda * clip(grad_{X_s} J_t(A_hat_s))]
  │
  └─► Prefix Execution (K_t <= H steps) ─► Re-observe & update episode record
```

## 3. Reviewer Backends & Configuration

No credentials or cluster endpoints are hardcoded in this repository. Configure reviewer backends via environment variables:

| Environment Variable | Used By | Purpose |
| :--- | :--- | :--- |
| `OPENAI_API_KEY` / `PREFLIGHT_API_KEY` | RoboDojo (`pi05_api_backend.py`) | API key for OpenAI-compatible Responses endpoint |
| `PREFLIGHT_API_URL` | RoboDojo (`pi05_api_backend.py`) | Custom API URL (defaults to `https://api.openai.com/v1/responses`) |
| `MG_RUNTIME_MODEL` | RoboDojo / RoboCasa365 | Reviewer model name |
| `MG_REVIEW_BACKEND` | RoboDojo | `codex` (default), `openai_api`, or `openai_api_fallback` |
| `MG_CODEX` / `MG_XR1_CODEX_BINARY` | RoboDojo / RoboCasa365 | Path to constrained Codex CLI binary (when using `codex` backend) |
| `PREFLIGHT_HTTPS_PROXY` | RoboDojo | Optional HTTPS proxy URL for reviewer CLI calls |
| `SAM2_ROOT` / `SAM2_CHECKPOINT` | RoboDojo (`pi05_v15_sam.py`) | Path to SAM2 repository and `sam2.1_hiera_large.pt` checkpoint |
| `TOOLS3D_ROOT` | RoboTwin (`tools3d.py`) | Directory holding local perception model repos/checkpoints |
| `PREFLIGHT_SAM_MODEL` | RoboCasa365 (`latency_sam.py`) | HuggingFace model ID or local path (defaults to `facebook/sam-vit-base`) |
| `MG_URDF` | RoboDojo (`dojo_fk.py`, `pi05_live_adapter.py`) | Path to ARX-X5 URDF (`X5A.urdf`) |
