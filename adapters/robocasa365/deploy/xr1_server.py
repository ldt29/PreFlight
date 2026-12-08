"""Inference server for the XR1 memory-token Lightning checkpoint."""

from __future__ import annotations

import argparse
import pickle
import socket
import struct
from pathlib import Path

import torch
from mmengine import Config

from mibot.models import MIMODEL


def require_complete_pcmb_checkpoint(model, missing_keys):
    """Reject deployment when the optional PCMB policy would be randomly initialized."""
    if not getattr(model, "memoryvla_pcmb_enabled", False):
        return
    missing = set(missing_keys)
    state_keys = set(model.state_dict())
    required_pcmb = {
        key
        for key in state_keys
        if key.startswith(("memoryvla_pcmb.", "memoryvla_pcmb_to_dit."))
    }
    if model.cross_cycle_history_fusion in ("gated_read", "joint_delta"):
        fusion_suffix = ".history_gate"
    elif model.cross_cycle_history_fusion == "group_prior_concat":
        fusion_suffix = ".history_prior_logit"
    else:
        fusion_suffix = None
    required_fusion = {
        key
        for key in state_keys
        if key.startswith("dit.layers.") and fusion_suffix and key.endswith(fusion_suffix)
    }
    missing_pcmb = sorted(required_pcmb & missing)
    missing_fusion = sorted(required_fusion & missing)
    if missing_pcmb or not required_pcmb or missing_fusion or not required_fusion:
        raise RuntimeError(
            "Refusing to serve an untrained or incomplete MemoryVLA PCMB checkpoint: "
            f"missing_pcmb={missing_pcmb[:8]}, missing_fusion={missing_fusion[:8]}, "
            f"required_pcmb_tensors={len(required_pcmb)}, "
            f"required_fusion_tensors={len(required_fusion)}"
        )


def load_model(checkpoint: str, config: str, device: str):
    cfg = Config.fromfile(config)
    model = MIMODEL.build(cfg.model.params.model)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state_dict = payload.get("state_dict", payload)
    state_dict = {
        key[len("model.") :]: value
        for key, value in state_dict.items()
        if key.startswith("model.")
    }
    incompatible = model.load_state_dict(state_dict, strict=False)
    require_complete_pcmb_checkpoint(model, incompatible.missing_keys)
    print(f"Loaded {checkpoint}; missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}")
    return model.eval().to(device=device, dtype=torch.bfloat16)


class Server:
    def __init__(self, model, host: str, port: int, device: str):
        self.model = model
        self.host = host
        self.port = port
        self.device = device

    @staticmethod
    def recv_all(conn, length):
        chunks = []
        received = 0
        while received < length:
            chunk = conn.recv(length - received)
            if not chunk:
                return None
            chunks.append(chunk)
            received += len(chunk)
        return b"".join(chunks)

    def run(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self.port))
            sock.listen(1)
            print(f"XR1 memory server listening on {self.host}:{self.port}", flush=True)
            while True:
                conn, _ = sock.accept()
                try:
                    while True:
                        header = self.recv_all(conn, 4)
                        if header is None:
                            break
                        size = struct.unpack(">I", header)[0]
                        body = self.recv_all(conn, size)
                        if body is None:
                            break
                        request = pickle.loads(body)
                        batch = {
                            key: value.to(self.device)
                            if isinstance(value, torch.Tensor)
                            else value
                            for key, value in request.items()
                            if key not in {"task_id"}
                        }
                        for key, value in list(batch.items()):
                            if isinstance(value, torch.Tensor) and value.is_floating_point():
                                batch[key] = value.to(dtype=torch.bfloat16)
                        # The released processor carries the evaluator's
                        # action horizon in action_mask (16 for RoboCasa365).
                        # Keep that horizon instead of hard-coding the 30-step
                        # training horizon; decode_action expects the same
                        # temporal length as its normalization statistics.
                        action_mask = batch.get("action_mask")
                        if not isinstance(action_mask, torch.Tensor) or action_mask.ndim != 3:
                            action_mask = torch.zeros(
                                (batch["input_ids"].shape[0], 16, 60),
                                device=self.device,
                                dtype=torch.bfloat16,
                            )
                            action_mask[..., :12] = 1
                        else:
                            action_mask = action_mask.to(device=self.device, dtype=torch.bfloat16)
                        batch["action_mask"] = action_mask
                        batch["action"] = torch.zeros(
                            (batch["input_ids"].shape[0], action_mask.shape[1], 60),
                            device=self.device,
                            dtype=torch.bfloat16,
                        )
                        with torch.inference_mode():
                            action = self.model.generate(batch)
                        response = pickle.dumps(action.float().cpu(), protocol=pickle.HIGHEST_PROTOCOL)
                        conn.sendall(struct.pack(">I", len(response)) + response)
                except Exception as error:
                    print(f"Error handling connection: {error}", flush=True)
                finally:
                    conn.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=10086)
    args = parser.parse_args()
    device = "cuda:0"
    model = load_model(args.checkpoint, args.config, device)
    Server(model, args.host, args.port, device).run()


if __name__ == "__main__":
    main()
