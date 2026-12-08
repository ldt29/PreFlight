"""Current-video XR1 action adapter service with checkpoint/noise identity echo."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import socket
import struct
import traceback

import numpy as np
from PIL import Image
import torch
from omegaconf import OmegaConf
from geometry_server import recv_all


def _released_current_messages(video_rgb, instruction, crop_ratio):
    from mibot.data.adaptive_kv_prompt import build_adaptive_kv_messages

    videos = []
    for view in range(3):
        frames = []
        for frame in video_rgb[:, view]:
            image = Image.fromarray(np.asarray(frame, dtype=np.uint8))
            if crop_ratio < 1.0:
                width, height = image.size
                crop_width = max(1, int(width * crop_ratio))
                crop_height = max(1, int(height * crop_ratio))
                left = (width - crop_width) // 2
                top = (height - crop_height) // 2
                image = image.crop(
                    (left, top, left + crop_width, top + crop_height)
                ).resize((width, height), Image.Resampling.BILINEAR)
            frames.append(image)
        videos.append(frames)
    messages = build_adaptive_kv_messages(videos, instruction)
    # Match train_memory_plan_fetch_place_lora._training_messages: the released
    # current-only prefix and <cot> turn are followed by the fixed 16-step
    # action-marker turn. CustomCollate uses that third turn as the boundary
    # between condition tokens and generated actions.
    messages.append({
        "role": "assistant",
        "content": [{
            "type": "text",
            "text": "".join(f"<a_{index}>" for index in range(16)) + "<score>",
        }],
    })
    return messages


def load_policy(config, branch, device, allow_engineering=False):
    from mibot.models import MIMODEL
    from mibot.models.VLA.action_lora import install_action_lora, load_action_lora_state
    cfg = OmegaConf.load(config)
    payload = torch.load(branch, map_location="cpu", weights_only=False)
    if payload.get("engineering_only", True) and not allow_engineering:
        raise ValueError("Engineering checkpoints require an explicit smoke-only override")
    runner = MIMODEL.build(OmegaConf.to_container(cfg.model, resolve=True))
    runner.configure_model()
    runner.to(device).eval()
    adapter = payload["adapter_manifest"]
    installed = install_action_lora(runner.model, rank=adapter["rank"], alpha=adapter["alpha"])
    if installed != adapter:
        raise ValueError("Action adapter architecture differs from checkpoint")
    load_action_lora_state(runner.model, payload["state_dict"])
    runner.model.eval()
    return runner.model, payload


def main():
    p = argparse.ArgumentParser()
    for name in ("config", "branch", "model-config"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--prompt-profile", choices=("geometry_dataset", "released_xr1_current"),
                   default="geometry_dataset")
    p.add_argument("--allow-engineering", action="store_true")
    args = p.parse_args()
    os.environ["XR1_MODEL_CONFIG"] = str(args.model_config.resolve())
    os.environ.setdefault("XR1_MEMORY_ATTENTION", "sdpa")
    os.environ.setdefault("XR1_SAFE_RMSNORM", "1")
    from mibot.data.collate.custom_collate import CustomCollate
    from mibot.data.geometry_policy_io import build_policy_item
    model, payload = load_policy(args.config, args.branch, args.device, args.allow_engineering)
    collate = CustomCollate()
    identity = hashlib.sha256(args.branch.read_bytes()).hexdigest()
    print(json.dumps(dict(event="action_adapter_ready", branch_sha256=identity,
                         engineering_only=payload.get("engineering_only", True),
                         prompt_profile=args.prompt_profile)), flush=True)
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", args.port))
        sock.listen(1)
        while True:
            conn, _ = sock.accept()
            with conn:
                try:
                    while True:
                        header = recv_all(conn, 4)
                        if header is None:
                            break
                        body = recv_all(conn, struct.unpack(">I", header)[0])
                        if body is None:
                            break
                        request = pickle.loads(body)
                        video = np.asarray(request["current_video_rgb"])
                        if video.shape[:2] != (4, 3) or request["crop_ratio"] != .95:
                            raise ValueError("Expected native four frames/three cameras and crop0.95")
                        if request["expected_branch_sha256"] != identity:
                            raise ValueError("Client requested a different action adapter")
                        item = build_policy_item(video, request["state"], request["instruction"],
                                                 horizon=16, crop_ratio=.95)
                        if args.prompt_profile == "released_xr1_current":
                            item["messages"] = _released_current_messages(
                                video, request["instruction"], request["crop_ratio"]
                            )
                        batch = {k: v.to(args.device) if torch.is_tensor(v) else v
                                 for k, v in collate([item]).items()}
                        for key in ("vlm_action_target", "vlm_action_mask", "vlm_action_actual_length"):
                            batch.pop(key, None)
                        seed = int(request["action_noise_seed"])
                        torch.manual_seed(seed)
                        torch.cuda.manual_seed_all(seed)
                        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                            actions = model.generate(batch)
                        if actions.shape != (1, 16, 60) or not torch.isfinite(actions).all():
                            raise ValueError("Invalid action adapter output")
                        metadata = dict(branch_sha256=identity, action_noise_seed=seed,
                                        engineering_only=payload.get("engineering_only", True),
                                        prompt_profile=args.prompt_profile)
                        response = pickle.dumps(dict(actions=actions.float().cpu(), metadata=metadata),
                                                protocol=pickle.HIGHEST_PROTOCOL)
                        conn.sendall(struct.pack(">I", len(response)) + response)
                        print(json.dumps(dict(event="action_adapter_query", **metadata)), flush=True)
                except Exception:
                    traceback.print_exc()


if __name__ == "__main__":
    main()
