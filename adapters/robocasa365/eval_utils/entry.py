# Copyright (C) 2026 Xiaomi Corporation.
"""Evaluate Xiaomi-Robotics-1 on RoboCasa365 through deploy/client.py."""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import os
import sys
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_DIR = REPO_ROOT / "deploy"
XR1_ROOT = REPO_ROOT / "xr1"
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))
if str(XR1_ROOT) not in sys.path:
    sys.path.insert(0, str(XR1_ROOT))

from client import Client  # noqa: E402
from mibot.data.adaptive_kv_prompt import (  # noqa: E402
    CROSS_CYCLE_PROMPT_ATTEMPT003_LEGACY,
    CROSS_CYCLE_PROMPT_RELEASE_V1,
    build_adaptive_kv_messages,
    build_cross_cycle_attempt003_legacy_messages,
    qwen_position_ids,
    qwen_video_processor_kwargs,
)
from mibot.server.runtime.client import Client as RuntimeClient  # noqa: E402


DEFAULT_MODEL_PATH = "XiaomiRobotics/Xiaomi-Robotics-1-RoboCasa365"
ROBOT_TYPE = "robocasa365"
STATE_DIM = 60
ACTION_DIM = 12
IMAGE_TOKEN_ID = 151655
VIDEO_TOKEN_ID = 151656
IM_START_TOKEN_ID = 151644
STATE_TOKEN_ID = 151670
DEFAULT_KV_MEMORY_OFFSETS = (1536, 1024, 768, 512, 384, 256, 192, 128, 96, 64, 48, 32, 24, 16, 12, 8)
DEFAULT_KV_MEMORY_IMAGE_SIZE = 128
DEFAULT_GEOMETRY_OFFSETS = (0, 8, 16, 32, 64, 128, 256, 512, 1024)
CAMERA_KEYS = (
    "video.robot0_agentview_left",
    "video.robot0_agentview_right",
    "video.robot0_eye_in_hand",
)


def quat_xyzw_to_axis_angle(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64).reshape(-1)
    norm = np.linalg.norm(quaternion)
    if norm < 1e-12:
        return np.zeros(3, dtype=np.float32)

    quaternion = quaternion / norm
    if quaternion[3] < 0:
        quaternion = -quaternion
    xyz = quaternion[:3]
    sin_half = np.linalg.norm(xyz)
    if sin_half < 1e-12:
        return np.zeros(3, dtype=np.float32)

    angle = 2.0 * np.arctan2(sin_half, np.clip(quaternion[3], -1.0, 1.0))
    return (xyz / sin_half * angle).astype(np.float32)


def observation_to_state(observation: dict[str, Any]) -> np.ndarray:
    """Build the EE-first 14D state used to train the RoboCasa365 policy."""
    state = np.concatenate(
        [
            np.asarray(observation["state.end_effector_position_relative"], dtype=np.float32).reshape(-1),
            quat_xyzw_to_axis_angle(observation["state.end_effector_rotation_relative"]),
            np.asarray(observation["state.gripper_qpos"], dtype=np.float32).reshape(-1),
            np.asarray(observation["state.base_position"], dtype=np.float32).reshape(-1),
            quat_xyzw_to_axis_angle(observation["state.base_rotation"]),
        ]
    ).astype(np.float32)
    if state.shape != (14,):
        raise ValueError(f"Expected a 14D RoboCasa365 state, got {state.shape}")
    return state


def collect_images(observation: dict[str, Any]) -> dict[str, np.ndarray]:
    return {
        key: np.ascontiguousarray(observation[key], dtype=np.uint8)
        for key in CAMERA_KEYS
    }


def task_success_diagnostics(env: Any, task_name: str) -> dict[str, Any] | None:
    """Return simulator-only success components for audit traces.

    This helper must only be called after environment reset/step. Its output is
    never added to observations or sent to the policy server.
    """
    base_env = getattr(env, "unwrapped", env)
    try:
        if task_name == "GetToastedBread":
            from robocasa.utils import object_utils as object_utils

            toaster = base_env.toaster
            slot_states = toaster.get_state(base_env)
            slots = []
            for slot_pair in range(len(slot_states.keys())):
                bread_contact = bool(
                    toaster.check_slot_contact(base_env, "obj", slot_pair=slot_pair)
                )
                turned_on = bool(
                    toaster.get_state(base_env, slot_pair=slot_pair)["turned_on"]
                )
                slots.append(
                    {
                        "slot_pair": slot_pair,
                        "bread_contact": bread_contact,
                        "turned_on": turned_on,
                    }
                )
            toaster_event_latched = bool(getattr(base_env, "toaster_on", False))
            bread_on_plate = bool(
                object_utils.check_obj_in_receptacle(base_env, "obj", "plate")
            )
            gripper_far = bool(object_utils.gripper_obj_far(base_env, "obj"))
            return {
                "task": task_name,
                "toaster_event_latched": toaster_event_latched,
                "bread_in_any_toaster_slot_now": any(s["bread_contact"] for s in slots),
                "bread_in_powered_slot_now": any(
                    s["bread_contact"] and s["turned_on"] for s in slots
                ),
                "toaster_slots": slots,
                "bread_on_plate_now": bread_on_plate,
                "gripper_far_from_bread_now": gripper_far,
                "success_predicate_recomputed": (
                    toaster_event_latched and bread_on_plate and gripper_far
                ),
            }

        if task_name == "LoadDishwasher":
            dishwasher = base_env.dishwasher
            dish_rack_contact = {
                name: bool(dishwasher.check_rack_contact(base_env, name))
                for name in ("dish0", "dish1")
            }
            door_closed = bool(dishwasher.is_closed(base_env, th=0.05))
            all_dishes_on_rack = all(dish_rack_contact.values())
            return {
                "task": task_name,
                "dish_rack_contact": dish_rack_contact,
                "all_dishes_on_rack": all_dishes_on_rack,
                "door_closed": door_closed,
                "success_predicate_recomputed": all_dishes_on_rack and door_closed,
            }
    except Exception as exc:
        # A diagnostic failure must not alter policy inference or rollout status.
        return {
            "task": task_name,
            "diagnostic_error": f"{type(exc).__name__}: {exc}",
        }
    return None


def sample_history(history: collections.deque[np.ndarray], length: int, interval: int) -> np.ndarray:
    items = list(history)
    if not items:
        raise ValueError("Observation history cannot be empty")
    indices = [
        max(0, len(items) - 1 - (length - 1 - index) * interval)
        for index in range(length)
    ]
    return np.ascontiguousarray(np.stack([items[index] for index in indices], axis=0))


def center_crop(image: np.ndarray, crop_ratio: float) -> Image.Image:
    pil_image = Image.fromarray(np.asarray(image, dtype=np.uint8))
    if crop_ratio >= 1.0:
        return pil_image

    width, height = pil_image.size
    crop_width = max(1, int(width * crop_ratio))
    crop_height = max(1, int(height * crop_ratio))
    left = (width - crop_width) // 2
    top = (height - crop_height) // 2
    cropped = pil_image.crop((left, top, left + crop_width, top + crop_height))
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    return cropped.resize((width, height), resampling)


def make_video_frame(observation: dict[str, Any]) -> np.ndarray:
    return np.ascontiguousarray(np.concatenate([observation[key] for key in CAMERA_KEYS], axis=1))


def resize_candidate_image(image: np.ndarray, size: int) -> np.ndarray:
    resized = Image.fromarray(np.asarray(image, dtype=np.uint8)).resize(
        (size, size), getattr(Image, "Resampling", Image).BILINEAR
    )
    return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))


class EvalClient:
    def __init__(
        self,
        model_path: str,
        host: str,
        port: int,
        robot_type: str,
        crop_ratio: float,
        adaptive_kv: bool = False,
        kv_memory_offsets: tuple[int, ...] = DEFAULT_KV_MEMORY_OFFSETS,
        kv_memory_image_size: int = DEFAULT_KV_MEMORY_IMAGE_SIZE,
        geometry_mode: str | None = None,
        geometry_offsets: tuple[int, ...] = DEFAULT_GEOMETRY_OFFSETS,
        cross_cycle_visual_kv: bool = False,
        cross_cycle_history_frames: int = 1,
        cross_cycle_current_prompt_profile: str = CROSS_CYCLE_PROMPT_RELEASE_V1,
        memoryvla_pcmb: bool = False,
        memoryvla_pcmb_history_entries: int | None = None,
        video_fps: float = 20.0,
    ) -> None:
        self.adaptive_kv = bool(adaptive_kv)
        self.cross_cycle_visual_kv = bool(cross_cycle_visual_kv)
        self.memoryvla_pcmb = bool(memoryvla_pcmb)
        self.runtime_memory_enabled = self.cross_cycle_visual_kv or self.memoryvla_pcmb
        self.cross_cycle_history_frames = int(cross_cycle_history_frames)
        self.memoryvla_pcmb_history_entries = (
            None if memoryvla_pcmb_history_entries is None
            else int(memoryvla_pcmb_history_entries)
        )
        self.cross_cycle_current_prompt_profile = str(cross_cycle_current_prompt_profile)
        if self.cross_cycle_current_prompt_profile not in (
            CROSS_CYCLE_PROMPT_RELEASE_V1,
            CROSS_CYCLE_PROMPT_ATTEMPT003_LEGACY,
        ):
            raise ValueError(
                "Unknown cross-cycle current-prompt profile: "
                f"{self.cross_cycle_current_prompt_profile}"
            )
        if not self.runtime_memory_enabled and (
            self.cross_cycle_current_prompt_profile != CROSS_CYCLE_PROMPT_RELEASE_V1
        ):
            raise ValueError("A cross-cycle prompt profile requires cross_cycle_visual_kv")
        if self.memoryvla_pcmb and self.cross_cycle_current_prompt_profile != CROSS_CYCLE_PROMPT_RELEASE_V1:
            raise ValueError("MemoryVLA PCMB evaluation requires the release current-prompt profile")
        if self.memoryvla_pcmb_history_entries is not None and not self.memoryvla_pcmb:
            raise ValueError("memoryvla_pcmb_history_entries requires memoryvla_pcmb")
        if self.memoryvla_pcmb_history_entries is not None and self.memoryvla_pcmb_history_entries < 0:
            raise ValueError("memoryvla_pcmb_history_entries must be non-negative")
        self.video_fps = float(video_fps)
        self.geometry_mode = geometry_mode
        self.geometry_offsets = tuple(geometry_offsets)
        self.kv_memory_offsets = tuple(int(offset) for offset in kv_memory_offsets)
        self.kv_memory_image_size = int(kv_memory_image_size)
        if self.runtime_memory_enabled:
            if self.adaptive_kv or geometry_mode:
                raise ValueError("Runtime memory methods require their own evaluator protocol")
            self.client = RuntimeClient(host=host, port=port, processor_path=model_path)
            self.memory_session_id = uuid.uuid4().hex
        else:
            self.client = Client(
                host=host, port=port, model_path=model_path,
                adaptive_kv=self.adaptive_kv or bool(geometry_mode)
            )
            self.memory_session_id = None
        self.processor = self.client.processor
        self.robot_type = robot_type
        self.crop_ratio = crop_ratio

        robot_types = (
            self.processor.list_robot_types()
            if hasattr(self.processor, "list_robot_types")
            else None
        )
        if robot_types is not None and robot_type not in robot_types:
            self.client.close()
            raise ValueError(
                f"Robot type {robot_type!r} is missing from the checkpoint. "
                f"Available robot types: {robot_types}."
            )
        logging.info("Loaded processor from %s; robot types: %s", model_path, robot_types)

    @staticmethod
    def _cross_cycle_neutral_messages(images: list[Image.Image]) -> list[dict[str, Any]]:
        if len(images) != len(CAMERA_KEYS):
            raise ValueError(f"expected {len(CAMERA_KEYS)} neutral camera images, got {len(images)}")
        camera_labels = ("Ego View", "Left-Wrist View", "Right-Wrist View")
        content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": "The following observations are captured from multiple views.\n# Ego View\n",
            }
        ]
        for index, (label, image) in enumerate(zip(camera_labels, images)):
            if index:
                content.append({"type": "text", "text": f"\n# {label}\n"})
            content.append({"type": "image", "image": image})
        content.append({
            "type": "text",
            "text": "\nEncode the visual context. The task is intentionally omitted. /no_cot",
        })
        return [
            {"role": "user", "content": content},
            {"role": "assistant", "content": [{"type": "text", "text": "<cot></cot>"}]},
        ]

    def _image_token_spans(self, inputs: dict[str, Any]) -> list[tuple[int, int]]:
        """Find still-image spans in a mixed video/still-image prompt."""
        image_grids = inputs.get("image_grid_thw")
        if image_grids is None:
            return []
        video_grids = inputs.get("video_grid_thw")
        if video_grids is not None:
            video_grids = torch.repeat_interleave(video_grids, video_grids[:, 0], dim=0).clone()
            video_grids[:, 0] = 1
        input_ids = inputs["input_ids"][0]
        merge = int(self.processor.image_processor.merge_size)
        image_index = video_index = cursor = 0
        spans = []
        while image_index < len(image_grids) or (
            video_grids is not None and video_index < len(video_grids)
        ):
            image_locations = (input_ids[cursor:] == IMAGE_TOKEN_ID).nonzero(as_tuple=False)
            video_locations = (input_ids[cursor:] == VIDEO_TOKEN_ID).nonzero(as_tuple=False)
            image_start = (
                cursor + int(image_locations[0, 0])
                if image_index < len(image_grids) and image_locations.numel()
                else input_ids.numel() + 1
            )
            video_start = (
                cursor + int(video_locations[0, 0])
                if video_grids is not None and video_index < len(video_grids) and video_locations.numel()
                else input_ids.numel() + 1
            )
            if image_start < video_start:
                _, height, width = (int(value) for value in image_grids[image_index])
                end = image_start + (height // merge) * (width // merge)
                if end > input_ids.numel() or not torch.all(input_ids[image_start:end] == IMAGE_TOKEN_ID):
                    raise ValueError("Still-image token span does not match image_grid_thw")
                spans.append((image_start, end))
                cursor = end
                image_index += 1
            elif video_start <= input_ids.numel():
                time, height, width = (int(value) for value in video_grids[video_index])
                cursor = video_start + time * (height // merge) * (width // merge)
                video_index += 1
            else:
                raise ValueError("Processor visual grids have no matching image/video token block")
        return spans

    def _build_messages(
        self,
        image_history: dict[str, np.ndarray],
        instruction: str,
        memory_history: dict[str, np.ndarray] | None = None,
        memory_offsets: tuple[int, ...] | None = None,
    ) -> list[dict[str, Any]]:
        videos = {
            key: [center_crop(frame, self.crop_ratio) for frame in image_history[key]]
            for key in CAMERA_KEYS
        }
        if (
            self.cross_cycle_visual_kv
            and self.cross_cycle_current_prompt_profile == CROSS_CYCLE_PROMPT_ATTEMPT003_LEGACY
        ):
            return build_cross_cycle_attempt003_legacy_messages(
                [videos[key] for key in CAMERA_KEYS], instruction
            )
        offsets = self.kv_memory_offsets if memory_offsets is None else memory_offsets
        history_views = None
        if memory_history is not None:
            history_views = [
                [
                    Image.fromarray(np.asarray(memory_history[key][time_index], dtype=np.uint8))
                    for key in CAMERA_KEYS
                ]
                for time_index in range(len(offsets))
            ]
        return build_adaptive_kv_messages(
            [videos[key] for key in CAMERA_KEYS],
            instruction,
            history_views=history_views,
            offsets=offsets if history_views is not None else (),
        )

    def infer(
        self,
        state_history: np.ndarray,
        video_history: dict[str, np.ndarray],
        instruction: str,
        memory_history: dict[str, np.ndarray] | None = None,
        memory_valid_mask: np.ndarray | None = None,
        memory_offsets: tuple[int, ...] | None = None,
        action_noise_seed: int | None = None,
        action_chunk_length: int | None = None,
        memory_episode_id: str | None = None,
        memory_control_step: int | None = None,
        memory_reset: bool = False,
        memory_timestamp: float | None = None,
        memory_history_frames: int | None = None,
        video_frame_indices: tuple[int, ...] | None = None,
        guide_context: dict | None = None,
    ) -> np.ndarray:
        state_history = np.asarray(state_history, dtype=np.float32)
        # XR1 consumes the current state as one token. The temporal visual
        # history is sent as native videos and, for the memory experiment, is
        # also sent to the added memory encoder.
        state = np.zeros((1, 1, STATE_DIM), dtype=np.float32)
        state[0, 0, : state_history.shape[-1]] = state_history[-1]
        if self.geometry_mode:
            if memory_history is None or memory_valid_mask is None or action_noise_seed is None:
                raise ValueError("Geometry inference requires explicit causal RGB history, validity, and noise seed")
            geometry_rgb = np.stack([memory_history[key] for key in CAMERA_KEYS], axis=1)
            current_video_rgb = np.stack([video_history[key] for key in CAMERA_KEYS], axis=1)
            actions = self.client(task_id=self.robot_type, geometry_mode=self.geometry_mode,
                geometry_rgb=geometry_rgb, geometry_ages=self.geometry_offsets,
                geometry_valid_times=np.asarray(memory_valid_mask, dtype=np.bool_),
                current_video_rgb=current_video_rgb, state=state, instruction=instruction,
                crop_ratio=self.crop_ratio, action_noise_seed=int(action_noise_seed))
            return np.asarray(actions[0,:,:ACTION_DIM].float().cpu(), dtype=np.float32)
        candidate_offsets = (
            self.kv_memory_offsets
            if memory_offsets is None
            else tuple(int(offset) for offset in memory_offsets)
        )
        if not candidate_offsets or len(candidate_offsets) != len(set(candidate_offsets)):
            raise ValueError("Adaptive KV candidate offsets must be non-empty and unique")

        messages = self._build_messages(
            video_history,
            instruction,
            memory_history=memory_history if self.adaptive_kv else None,
            memory_offsets=candidate_offsets,
        )
        if self.adaptive_kv:
            if memory_history is None:
                raise ValueError("Adaptive KV inference requires candidate memory images")
            # Match CustomCollate's render-then-process path and shared explicit
            # 3-axis positions so the selector query hidden state is aligned.
            rendered = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            images = [
                item["image"]
                for message in messages
                if message["role"] == "user"
                for item in message["content"]
                if item.get("type") == "image"
            ]
            videos = [
                item["video"]
                for message in messages
                if message["role"] == "user"
                for item in message["content"]
                if item.get("type") == "video"
            ]
            inputs = self.processor(
                text=[rendered],
                images=images or None,
                videos=videos or None,
                return_tensors="pt",
                do_resize=False,
                state=state,
                robot_type=self.robot_type,
            )
            inputs["position_ids"] = qwen_position_ids(
                inputs, int(self.processor.image_processor.merge_size)
            )
            input_ids = inputs["input_ids"][0]
            if bool((input_ids == STATE_TOKEN_ID).any()):
                raise ValueError("Adaptive KV must preserve the native prompt without a VLM <state> token")
            image_grids = inputs.get("image_grid_thw")
            expected_images = len(candidate_offsets) * len(CAMERA_KEYS)
            if image_grids is None or len(image_grids) != expected_images:
                raise ValueError(
                    "Adaptive KV prompt image count does not match synchronized history candidates: "
                    f"expected {expected_images}, got {0 if image_grids is None else len(image_grids)}"
                )
            image_spans = self._image_token_spans(inputs)
            if len(image_spans) != expected_images:
                raise ValueError(
                    f"Expected {expected_images} still-image spans, found {len(image_spans)}"
                )
            message_starts = (input_ids[: image_spans[0][0]] == IM_START_TOKEN_ID).nonzero(
                as_tuple=False
            ).flatten()
            if message_starts.numel() < 3:
                raise ValueError(
                    "Adaptive KV prompt must contain native user/assistant turns followed by history"
                )
            current_condition_end = int(message_starts[-1])
            if current_condition_end <= 0:
                raise ValueError("Adaptive KV current-condition prefix is empty")
            frame_spans = [
                (image_spans[index][0], image_spans[index + len(CAMERA_KEYS) - 1][1])
                for index in range(0, len(image_spans), len(CAMERA_KEYS))
            ]
            inputs["kv_memory_spans"] = torch.tensor([frame_spans], dtype=torch.long)
            inputs["kv_memory_offsets"] = torch.tensor([candidate_offsets], dtype=torch.long)
            if memory_valid_mask is None:
                raise ValueError("Adaptive KV inference requires a validity mask for history candidates")
            valid = np.asarray(memory_valid_mask, dtype=np.bool_)
            if valid.shape != (len(candidate_offsets),):
                raise ValueError(
                    f"Expected {len(candidate_offsets)} validity values, got {valid.shape}"
                )
            inputs["kv_memory_valid_mask"] = torch.from_numpy(valid[None])
            inputs["action_vlm_condition_segments"] = torch.tensor(
                [[0, current_condition_end]], dtype=torch.long
            )
            # Match the candidate-isolation contract used by the training
            # collator. The released native prompt is the action-condition
            # prefix; history begins in the next user turn. The robot state is
            # still passed to the action head through the processor's `state`
            # field, matching native B0 without adding a VLM token.
            inputs["action_segments"] = torch.tensor(
                [[0, int(input_ids.shape[-1])]], dtype=torch.long
            )
        elif self.runtime_memory_enabled:
            if video_frame_indices is None:
                raise ValueError("Runtime-memory inference requires source frame indices for current video timestamps")
            processor_kwargs = {}
            if self.cross_cycle_current_prompt_profile == CROSS_CYCLE_PROMPT_RELEASE_V1:
                processor_kwargs["videos_kwargs"] = qwen_video_processor_kwargs(
                    video_frame_indices,
                    self.video_fps,
                    len(CAMERA_KEYS),
                )
            rendered = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            images = [
                item["image"]
                for message in messages
                if message["role"] == "user"
                for item in message["content"]
                if item.get("type") == "image"
            ]
            videos = [
                item["video"]
                for message in messages
                if message["role"] == "user"
                for item in message["content"]
                if item.get("type") == "video"
            ]
            inputs = self.processor(
                text=[rendered],
                images=images or None,
                videos=videos or None,
                **processor_kwargs,
                return_tensors="pt",
                do_resize=False,
                state=state,
                robot_type=self.robot_type,
            )
            if memory_episode_id is None or memory_control_step is None:
                raise ValueError(
                    "Runtime-memory inference requires an episode ID and absolute control step"
                )
            if self.cross_cycle_visual_kv or self.memoryvla_pcmb:
                current_images = [
                    center_crop(np.asarray(video_history[key][-1]), self.crop_ratio)
                    for key in CAMERA_KEYS
                ]
                neutral_messages = self._cross_cycle_neutral_messages(current_images)
                neutral_rendered = self.processor.apply_chat_template(
                    neutral_messages, tokenize=False, add_generation_prompt=False
                )
                neutral_images = [
                    item["image"]
                    for message in neutral_messages
                    if message["role"] == "user"
                    for item in message["content"]
                    if item.get("type") == "image"
                ]
                neutral = self.processor(
                    text=[neutral_rendered],
                    images=neutral_images or None,
                    return_tensors="pt",
                    do_resize=False,
                    padding=True,
                    state=np.zeros_like(state),
                    robot_type=self.robot_type,
                )
                for key in ("input_ids", "attention_mask", "pixel_values", "image_grid_thw"):
                    if key in neutral:
                        inputs[f"cross_cycle_neutral_{key}"] = neutral[key]
                if self.memoryvla_pcmb:
                    spans = self._image_token_spans(neutral)
                    if len(spans) != len(CAMERA_KEYS):
                        raise ValueError(
                            "MemoryVLA PCMB neutral capture must contain one image span per camera"
                        )
                    inputs["cross_cycle_history_image_spans"] = torch.tensor(
                        [spans], dtype=torch.long
                    )
                    inputs["cross_cycle_history_valid"] = torch.ones((1,), dtype=torch.bool)
                    inputs["cross_cycle_history_timestamps"] = torch.tensor(
                        [
                            float(memory_control_step) / self.video_fps
                            if memory_timestamp is None else float(memory_timestamp)
                        ],
                        dtype=torch.float32,
                    )
        else:
            rendered = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=False
            )
            images = [
                item["image"]
                for message in messages
                if message["role"] == "user"
                for item in message["content"]
                if item.get("type") == "image"
            ]
            videos = [
                item["video"]
                for message in messages
                if message["role"] == "user"
                for item in message["content"]
                if item.get("type") == "video"
            ]
            inputs = self.processor(
                text=[rendered],
                images=images or None,
                videos=videos or None,
                return_tensors="pt",
                do_resize=False,
                state=state,
                robot_type=self.robot_type,
            )
        if self.runtime_memory_enabled:
            # Qwen3-VL's generic processor ignores XR1's `state` keyword. Keep
            # proprioception explicit in this runtime payload, as the action
            # expert requires it independently of prompt tokenization.
            inputs["state"] = torch.from_numpy(state)
        request = dict(inputs)
        if guide_context is not None:request['guide_context']=guide_context
        if not self.runtime_memory_enabled:
            request["task_id"] = self.robot_type
        if action_noise_seed is not None:
            request["action_noise_seed"] = int(action_noise_seed)
        if action_chunk_length is not None:
            action_chunk_length = int(action_chunk_length)
            if action_chunk_length < 1:
                raise ValueError("action_chunk_length must be positive")
            action_mask = torch.zeros((1, action_chunk_length, 60), dtype=torch.float32)
            action_mask[..., :ACTION_DIM] = 1.0
            request["action_mask"] = action_mask
            if self.runtime_memory_enabled:
                request["action_chunk_length"] = action_chunk_length
        if self.runtime_memory_enabled:
            if not 0 <= int(memory_control_step) or (memory_reset and int(memory_control_step) != 0):
                raise ValueError("memory reset is only valid at absolute control step zero")
            request["cross_cycle_memory_session_id"] = self.memory_session_id
            request["cross_cycle_memory_episode_id"] = str(memory_episode_id)
            request["cross_cycle_memory_control_step"] = int(memory_control_step)
            request["cross_cycle_memory_reset"] = bool(memory_reset)
            request["cross_cycle_memory_timestamp"] = (
                float(memory_control_step)
                if memory_timestamp is None
                else float(memory_timestamp)
            )
            request["cross_cycle_memory_frame_id"] = (
                f"{memory_episode_id}:{int(memory_control_step)}"
            )
            request["cross_cycle_memory_context_fingerprint"] = (
                "xr1_neutral_visual_context_v1"
                if self.cross_cycle_visual_kv
                else "xr1_pcmb_current_condition_v1"
            )
            if self.cross_cycle_visual_kv:
                request["cross_cycle_memory_history_frames"] = (
                    int(memory_history_frames)
                    if memory_history_frames is not None
                    else int(self.cross_cycle_history_frames)
                )
            if self.memoryvla_pcmb:
                if self.memoryvla_pcmb_history_entries is not None:
                    request["memoryvla_pcmb_history_entries"] = self.memoryvla_pcmb_history_entries
        if self.adaptive_kv:
            # The processor emits this field, while action_vlm_condition_segments
            # limits the VLM cache to the state placeholder just like training.
            request["state"] = state
        elif not self.runtime_memory_enabled and os.environ.get("XR1_MEMORY_EVAL", "0") == "1":
            if memory_history is None:
                memory_history = video_history
            views = []
            for key in CAMERA_KEYS:
                frames = torch.from_numpy(np.ascontiguousarray(memory_history[key])).permute(0, 3, 1, 2).float() / 255.0
                frames = torch.nn.functional.interpolate(
                    frames, size=(64, 64), mode="bilinear", align_corners=False
                )
                views.append(frames)
            request["memory_frames"] = torch.stack(views, dim=1).unsqueeze(0)

        if self.runtime_memory_enabled:
            actions = self.client.infer_payload(request)
            actions = actions[0, :, :ACTION_DIM].float().cpu().numpy()
        else:
            actions = self.client(**request)
            actions = actions[0, :, :ACTION_DIM].float().cpu().numpy()
        return np.asarray(actions, dtype=np.float32)

    def close(self) -> None:
        self.client.close()


def create_eval_client(args: argparse.Namespace, host: str, port: int):
    """Build the client matching the selected request and response contract."""
    common = dict(
        model_path=args.model_path,
        host=host,
        port=port,
        robot_type=args.robot_type,
        crop_ratio=args.crop_ratio,
        adaptive_kv=bool(args.adaptive_kv),
        kv_memory_offsets=tuple(args.kv_memory_offsets),
        kv_memory_image_size=args.kv_memory_image_size,
        geometry_mode=getattr(args, "geometry_mode", None),
        geometry_offsets=tuple(getattr(args, "geometry_offsets", DEFAULT_GEOMETRY_OFFSETS)),
        video_fps=float(getattr(args, "video_fps", 20)),
    )
    if bool(getattr(args, "native_vlm_kv", False)):
        native_client_dir = (
            REPO_ROOT / "agent4_code" / "robocasa365_16x16" / "native_vlm_kv_v1"
        )
        if str(native_client_dir) not in sys.path:
            sys.path.insert(0, str(native_client_dir))
        from native_eval_client import NativeEvalClient

        return NativeEvalClient(
            **common,
            task_fingerprint=getattr(args, "native_kv_task_fingerprint", None),
            native_kv_history_cycles=getattr(args, "native_kv_history_cycles", None),
        )
    return EvalClient(
        **common,
        cross_cycle_visual_kv=bool(getattr(args, "cross_cycle_visual_kv", False)),
        cross_cycle_history_frames=int(getattr(args, "cross_cycle_history_frames", 1)),
        cross_cycle_current_prompt_profile=str(
            getattr(args, "cross_cycle_current_prompt_profile", CROSS_CYCLE_PROMPT_RELEASE_V1)
        ),
        memoryvla_pcmb=bool(getattr(args, "memoryvla_pcmb", False)),
        memoryvla_pcmb_history_entries=getattr(args, "memoryvla_pcmb_history_entries", None),
    )


def reset_env(env: Any, seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        return env.reset(seed=seed)
    except TypeError as error:
        raise RuntimeError(
            "This evaluator requires a RoboCasa version whose reset() accepts a seed."
        ) from error


def verify_mujoco_version_if_requested():
    """Fail before environment construction when a reviewed version is specified."""
    expected = os.environ.get("XR1_EXPECT_MUJOCO_VERSION")
    if expected is None:
        return None
    if expected not in ("3.2.6", "3.3.1"):
        raise ValueError("unsupported reviewed MuJoCo version")
    import mujoco
    native = mujoco.mj_versionString()
    if mujoco.__version__ != expected or native != expected:
        raise RuntimeError("actual MuJoCo version differs from reviewed version")
    return expected


def record_initial_observation_if_requested(task, seed, observation):
    """Optionally save an exclusive, policy-visible reset receipt before actions."""
    directory = os.environ.get("XR1_INITIAL_OBSERVATION_DIR")
    if directory is None:
        return None
    root = Path(directory)
    if not root.is_absolute() or not root.is_dir() or root.is_symlink():
        raise ValueError("initial observation directory must be an existing absolute directory")
    from initial_observation_digest import episode_receipt
    receipt = episode_receipt(task, seed, "XR1", observation)
    path = root / f"{task}_{seed}.json"
    with path.open("x", encoding="utf-8") as handle:
        json.dump(receipt, handle, indent=2, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    return path


def record_policy_observation_frames_if_requested(task, seed, observation, phase):
    """Save only policy-visible cameras for offline dev failure analysis."""
    if os.environ.get("VPM_CAPTURE_POLICY_FRAMES") != "1":
        return
    if phase not in ("initial", "final"):
        raise ValueError("invalid capture phase")
    directory = Path(os.environ["XR1_INITIAL_OBSERVATION_DIR"])
    if not directory.is_absolute() or not directory.is_dir() or directory.is_symlink():
        raise ValueError("invalid policy observation directory")
    for index, key in enumerate(CAMERA_KEYS):
        path = directory / f"{task}_{seed}_{phase}_{index}.png"
        with path.open("xb") as handle:
            Image.fromarray(np.asarray(observation[key], dtype=np.uint8)).save(handle, format="PNG")


def evaluate_task(
    env_name: str,
    task_index: int,
    args: argparse.Namespace,
    client: EvalClient,
    gym: Any,
    get_task_horizon: Any,
    convert_action: Any,
    output_dir: Path,
    episode_indices: list[int] | None = None,
    show_progress: bool = True,
    write_task_stats: bool = True,
) -> dict[str, Any]:
    geometry_mode = getattr(args, "geometry_mode", None)
    cross_cycle_enabled = bool(getattr(args, "cross_cycle_visual_kv", False))
    memoryvla_pcmb_enabled = bool(getattr(args, "memoryvla_pcmb", False))
    native_kv_enabled = bool(getattr(args, "native_vlm_kv", False))
    memory_protocol_enabled = cross_cycle_enabled or native_kv_enabled or memoryvla_pcmb_enabled
    use_candidate_history = args.adaptive_kv or bool(geometry_mode)
    candidate_offsets = args.geometry_offsets if geometry_mode else args.kv_memory_offsets
    candidate_size = 256 if geometry_mode else args.kv_memory_image_size
    task_dir = output_dir / env_name
    task_dir.mkdir(parents=True, exist_ok=True)
    verify_mujoco_version_if_requested()
    env = gym.make(f"robocasa/{env_name}", split=args.split, seed=args.seed)
    horizon = args.horizon if args.horizon is not None else get_task_horizon(env_name)
    episode_results = []

    episodes = range(args.num_trials) if episode_indices is None else episode_indices
    try:
        for episode in tqdm(episodes, desc=env_name, disable=not show_progress):
            global_episode_index = task_index * args.num_trials + episode
            episode_seed = args.seed + global_episode_index
            memory_episode_id = (
                f"{env_name}:seed{episode_seed}:global{global_episode_index}"
                if memory_protocol_enabled else None
            )
            cross_cycle_episode_id = memory_episode_id if cross_cycle_enabled else None
            observation, _ = reset_env(env, episode_seed)
            record_policy_observation_frames_if_requested(env_name, episode_seed, observation, "initial")
            initial_receipt_path = record_initial_observation_if_requested(env_name, episode_seed, observation)
            initial_receipt_sha256 = hashlib.sha256(initial_receipt_path.read_bytes()).hexdigest() if initial_receipt_path is not None else None
            instruction = observation["annotation.human.task_description"]
            if os.environ.get("VPM_PARAPHRASE_RULES"):
                rules = json.loads(os.environ["VPM_PARAPHRASE_RULES"])
                original_instruction = instruction
                for rule in rules:
                    if not isinstance(rule, list) or len(rule) != 2 or not all(isinstance(x, str) and x for x in rule):
                        raise ValueError("invalid VPM paraphrase rule")
                    matches = instruction.count(rule[0])
                    if matches > 1:
                        raise ValueError("VPM paraphrase rule matched more than once")
                    if matches == 1:
                        instruction = instruction.replace(rule[0], rule[1])
                if instruction == original_instruction:
                    raise ValueError("VPM paraphrase had no matching rule; refusing mislabeled P1")
            if os.environ.get("VPM_CAPTURE_POLICY_FRAMES") == "1":
                metadata_path = Path(os.environ["XR1_INITIAL_OBSERVATION_DIR"]) / f"{env_name}_{episode_seed}_instruction.json"
                with metadata_path.open("x", encoding="utf-8") as handle:
                    json.dump({"official_instruction": observation["annotation.human.task_description"], "policy_instruction": instruction}, handle)

            memory_history = getattr(args, "memory_history", None) or args.obs_history
            memory_interval = getattr(args, "memory_interval", None) or args.obs_interval
            queue_length = max(
                (args.obs_history - 1) * args.obs_interval + 1,
                (memory_history - 1) * memory_interval + 1,
            )
            image_queues = {
                key: collections.deque(maxlen=queue_length) for key in CAMERA_KEYS
            }
            kv_image_queues = None
            if use_candidate_history:
                kv_queue_length = max(candidate_offsets) + 1
                kv_image_queues = {
                    key: collections.deque(maxlen=kv_queue_length) for key in CAMERA_KEYS
                }
            state_queue: collections.deque[np.ndarray] = collections.deque(maxlen=queue_length)
            initial_images = collect_images(observation)
            for key, image in initial_images.items():
                image_queues[key].append(image)
                if use_candidate_history:
                    kv_image_queues[key].append(resize_candidate_image(image, candidate_size))
            state_queue.append(observation_to_state(observation))

            action_plan: collections.deque[np.ndarray] = collections.deque()
            memory_selections = []
            video_frames = []
            rollout_failure_reason = None
            trace_path = None
            cross_cycle_trace_path = None
            memoryvla_pcmb_trace_path = None
            native_kv_trace_path = None
            cross_cycle_queries: list[dict[str, Any]] = []
            cross_cycle_stored_frame_ids: list[str] = []
            cross_cycle_stored_control_steps: list[int] = []
            memoryvla_pcmb_queries: list[dict[str, Any]] = []
            native_kv_queries: list[dict[str, Any]] = []
            native_kv_appended_by_step: list[tuple[int, list[str]]] = []
            native_kv_all_source_ids: list[str] = []
            native_kv_last_bank_bytes = 0
            native_kv_bank_fingerprint = None
            task_success_diagnostic_path = None
            latest_task_success_diagnostics = None
            if args.adaptive_kv:
                trace_dir = task_dir / "adaptive_kv_traces"
                trace_dir.mkdir(parents=True, exist_ok=True)
                trace_path = trace_dir / (
                    f"episode_{episode:03d}_seed_{episode_seed}_pid_{os.getpid()}.jsonl"
                )
            if cross_cycle_enabled:
                trace_dir = task_dir / "cross_cycle_memory_traces"
                trace_dir.mkdir(parents=True, exist_ok=True)
                cross_cycle_trace_path = trace_dir / (
                    f"episode_{episode:03d}_seed_{episode_seed}_pid_{os.getpid()}.jsonl"
                )
            if memoryvla_pcmb_enabled:
                trace_dir = task_dir / "memoryvla_pcmb_traces"
                trace_dir.mkdir(parents=True, exist_ok=True)
                memoryvla_pcmb_trace_path = trace_dir / (
                    f"episode_{episode:03d}_seed_{episode_seed}_pid_{os.getpid()}.jsonl"
                )
            if native_kv_enabled:
                trace_dir = task_dir / "native_vlm_kv_traces"
                trace_dir.mkdir(parents=True, exist_ok=True)
                native_kv_trace_path = trace_dir / (
                    f"episode_{episode:03d}_seed_{episode_seed}_pid_{os.getpid()}.jsonl"
                )
            if getattr(args, "capture_task_diagnostics", False):
                initial_diagnostics = task_success_diagnostics(env, env_name)
                if initial_diagnostics is not None:
                    diagnostic_dir = task_dir / "task_success_diagnostics"
                    diagnostic_dir.mkdir(parents=True, exist_ok=True)
                    task_success_diagnostic_path = diagnostic_dir / (
                        f"episode_{episode:03d}_seed_{episode_seed}_pid_{os.getpid()}.jsonl"
                    )
                    latest_task_success_diagnostics = initial_diagnostics
                    with task_success_diagnostic_path.open("a", encoding="utf-8") as file:
                        file.write(json.dumps({
                            "episode": episode,
                            "seed": episode_seed,
                            "step": 0,
                            "phase": "post_reset",
                            "reported_success": None,
                            "diagnostic_scope": "simulator_only_never_sent_to_policy",
                            "components": initial_diagnostics,
                        }) + "\n")
                        file.flush()
            capture_video = args.save_videos or args.save_failure_videos
            if capture_video:
                video_frames.append(make_video_frame(observation))

            success = False
            steps = 0
            action_noise_seeds = []
            action_noise_seed_echoes = []
            geometry_queries = []
            while steps < horizon:
                if not action_plan:
                    states = sample_history(state_queue, args.obs_history, args.obs_interval)
                    video_images = {
                        key: sample_history(queue, args.obs_history, args.obs_interval)
                        for key, queue in image_queues.items()
                    }
                    memory_images = {
                        key: sample_history(queue, memory_history, memory_interval)
                        for key, queue in image_queues.items()
                    }
                    candidate_images = None
                    candidate_valid = None
                    if use_candidate_history:
                        candidate_images = {}
                        for key, queue in kv_image_queues.items():
                            available = list(queue)
                            candidate_images[key] = np.stack([
                                available[max(0, len(available) - 1 - offset)]
                                for offset in candidate_offsets
                            ])
                        candidate_valid = np.asarray(
                            [steps >= offset for offset in candidate_offsets], dtype=np.bool_
                        )
                    action_noise_seed = episode_seed * 1_000_003 + steps
                    action_noise_seeds.append(action_noise_seed)
                    action_chunk = client.infer(
                        states,
                        video_images,
                        instruction,
                        memory_history=candidate_images if use_candidate_history else memory_images,
                        memory_valid_mask=candidate_valid,
                        action_noise_seed=action_noise_seed,
                        action_chunk_length=args.action_chunk_length,
                        memory_episode_id=memory_episode_id,
                        memory_control_step=steps if memory_protocol_enabled else None,
                        memory_reset=(steps == 0) if memory_protocol_enabled else False,
                        memory_timestamp=(
                            steps / float(getattr(args, "video_fps", 20))
                            if memory_protocol_enabled else None
                        ),
                        memory_history_frames=(
                            getattr(args, "native_kv_history_cycles", None)
                            if native_kv_enabled
                            else (
                                int(args.cross_cycle_history_frames)
                                if cross_cycle_enabled else None
                            )
                        ),
                        video_frame_indices=(
                            tuple(
                                max(0, steps - (args.obs_history - 1 - index) * args.obs_interval)
                                for index in range(args.obs_history)
                            )
                            if memory_protocol_enabled else None
                        ),
                    )
                    reply_metadata = getattr(client.client, "last_metadata", None) or {}
                    noise_echo = reply_metadata.get("action_noise_seed")
                    action_noise_seed_echoes.append(noise_echo)
                    if noise_echo is not None and noise_echo != action_noise_seed:
                        raise RuntimeError("Server echoed a different action-noise seed")
                    if memoryvla_pcmb_enabled and noise_echo != action_noise_seed:
                        raise RuntimeError("MemoryVLA PCMB server did not echo the requested action-noise seed")
                    if getattr(args, "require_action_noise_echo", False) and noise_echo != action_noise_seed:
                        raise RuntimeError("Server did not acknowledge the requested action-noise seed")
                    cross_cycle_query = None
                    memoryvla_pcmb_query = None
                    if cross_cycle_enabled:
                        memory_metadata = reply_metadata.get("cross_cycle_memory")
                        if not isinstance(memory_metadata, dict):
                            raise RuntimeError("Server did not return cross-cycle memory diagnostics")
                        history_budget = int(args.cross_cycle_history_frames)
                        expected_selected = (
                            cross_cycle_stored_frame_ids[-history_budget:]
                            if history_budget else []
                        )
                        selected_frame_ids = list(memory_metadata.get("selected_frame_ids", []))
                        expected_current_frame_id = f"{cross_cycle_episode_id}:{steps}"
                        if selected_frame_ids != expected_selected:
                            raise RuntimeError(
                                "Cross-cycle KV read did not match the strictly prior frame selection: "
                                f"expected={expected_selected}, actual={selected_frame_ids}"
                            )
                        expected_age_steps = (
                            [
                                steps - previous_step
                                for previous_step in cross_cycle_stored_control_steps[-history_budget:]
                            ]
                            if history_budget else []
                        )
                        actual_age_steps = list(
                            memory_metadata.get("selected_control_step_ages", [])
                        )
                        if actual_age_steps != expected_age_steps:
                            raise RuntimeError(
                                "Cross-cycle KV timestamps/ages disagree with stored control steps: "
                                f"expected={expected_age_steps}, actual={actual_age_steps}"
                            )
                        if memory_metadata.get("history_position_policy") != "selected_cycle_ordinal":
                            raise RuntimeError(
                                "Cross-cycle KV position policy differs from the K=1 training contract"
                            )
                        history_tokens = int(memory_metadata.get("history_tokens", -1))
                        if (expected_selected and history_tokens <= 0) or (
                            not expected_selected and history_tokens != 0
                        ):
                            raise RuntimeError(
                                "Cross-cycle KV token count disagrees with selected frame IDs"
                            )
                        if memory_metadata.get("stored_frame_id") != expected_current_frame_id:
                            raise RuntimeError("Server did not append this observation after inference")
                        if int(memory_metadata.get("control_step", -1)) != steps:
                            raise RuntimeError("Server echoed a different cross-cycle control step")
                        if bool(memory_metadata.get("reset")) != (steps == 0):
                            raise RuntimeError("Server echoed a different cross-cycle reset state")
                        if expected_selected and memory_metadata.get("current_anchor_t") is None:
                            raise RuntimeError("History KV read has no current-condition RoPE anchor")
                        cross_cycle_query = {
                            "task": env_name,
                            "episode": episode,
                            "seed": episode_seed,
                            "episode_id": cross_cycle_episode_id,
                            "session_id": getattr(client, "memory_session_id", None),
                            "control_step": steps,
                            "timestamp_seconds": steps / float(getattr(args, "video_fps", 20)),
                            "reset": steps == 0,
                            "current_prompt_profile": self.cross_cycle_current_prompt_profile,
                            "current_video_processor_clock": (
                                "fallback_24fps_no_video_metadata"
                                if self.cross_cycle_current_prompt_profile
                                == CROSS_CYCLE_PROMPT_ATTEMPT003_LEGACY
                                else f"source_{self.video_fps:g}fps_metadata"
                            ),
                            "action_noise_seed": action_noise_seed,
                            "action_noise_seed_echo": noise_echo,
                            **memory_metadata,
                        }
                        cross_cycle_stored_frame_ids.append(expected_current_frame_id)
                        cross_cycle_stored_control_steps.append(steps)
                        cross_cycle_queries.append(cross_cycle_query)
                    if memoryvla_pcmb_enabled:
                        memory_metadata = reply_metadata.get("cross_cycle_memory")
                        if not isinstance(memory_metadata, dict):
                            raise RuntimeError("Server did not return MemoryVLA PCMB diagnostics")
                        if memory_metadata.get("method") != "memoryvla_pcmb":
                            raise RuntimeError("Server returned diagnostics for a different memory method")
                        if memory_metadata.get("session_id") != client.memory_session_id:
                            raise RuntimeError("MemoryVLA PCMB server echoed a different session")
                        if memory_metadata.get("episode_id") != memory_episode_id:
                            raise RuntimeError("MemoryVLA PCMB server echoed a different episode")
                        if int(memory_metadata.get("control_step", -1)) != steps:
                            raise RuntimeError("MemoryVLA PCMB server echoed a different control step")
                        expected_timestamp = steps / float(getattr(args, "video_fps", 20))
                        actual_timestamp = float(memory_metadata.get("timestamp", float("nan")))
                        if not np.isclose(actual_timestamp, expected_timestamp, rtol=0.0, atol=1e-7):
                            raise RuntimeError("MemoryVLA PCMB server echoed a different timestamp")
                        if bool(memory_metadata.get("reset")) != (steps == 0):
                            raise RuntimeError("MemoryVLA PCMB server echoed a different reset state")
                        if memory_metadata.get("frame_id") != f"{memory_episode_id}:{steps}":
                            raise RuntimeError("MemoryVLA PCMB server echoed a different frame ID")
                        rows = memory_metadata.get("rows")
                        if not isinstance(rows, list) or len(rows) != 1:
                            raise RuntimeError("MemoryVLA PCMB evaluation expects one audited memory row")
                        row = rows[0]
                        if row.get("episode_id") != memory_episode_id:
                            raise RuntimeError("MemoryVLA PCMB row used a different episode bank")
                        capacity = int(row.get("bank_capacity", 0))
                        if capacity < 1:
                            raise RuntimeError("MemoryVLA PCMB reported an invalid bank capacity")
                        requested_limit = getattr(args, "memoryvla_pcmb_history_entries", None)
                        if row.get("history_entry_limit") != requested_limit:
                            raise RuntimeError("MemoryVLA PCMB used a different history-entry budget")
                        expected_before = min(len(memoryvla_pcmb_queries), capacity)
                        expected_read = (
                            expected_before
                            if requested_limit is None
                            else min(expected_before, int(requested_limit))
                        )
                        if int(row.get("bank_entries_before", -1)) != expected_before:
                            raise RuntimeError("MemoryVLA PCMB bank size before read disagrees with the episode ledger")
                        if int(row.get("history_entries_read", -1)) != expected_read:
                            raise RuntimeError("MemoryVLA PCMB history read count disagrees with its budget")
                        if int(row.get("bank_entries_after", -1)) != min(expected_before + 1, capacity):
                            raise RuntimeError("MemoryVLA PCMB did not append the current observation")
                        selected_timestamps = [
                            float(value) for value in row.get("selected_history_timestamps", [])
                        ]
                        if len(selected_timestamps) != expected_read:
                            raise RuntimeError("MemoryVLA PCMB selected timestamps disagree with the read count")
                        if any(value >= expected_timestamp for value in selected_timestamps):
                            raise RuntimeError("MemoryVLA PCMB read included a current or future observation")
                        if selected_timestamps != sorted(selected_timestamps):
                            raise RuntimeError("MemoryVLA PCMB history timestamps are not chronological")
                        if not bool(row.get("strict_past_read")):
                            raise RuntimeError("MemoryVLA PCMB did not confirm a strict-past read")
                        stored_latest = row.get("stored_latest_timestamp")
                        if stored_latest is None or not np.isclose(
                            float(stored_latest), expected_timestamp, rtol=0.0, atol=1e-7
                        ):
                            raise RuntimeError("MemoryVLA PCMB did not append the current timestamp")
                        if row.get("current_vlm_forward_calls") != 1 or row.get(
                            "neutral_capture_vlm_forward_calls"
                        ) != 1:
                            raise RuntimeError(
                                "MemoryVLA PCMB requires one current-condition VLM pass and one task-free capture pass"
                            )
                        memoryvla_pcmb_query = {
                            "task": env_name,
                            "episode": episode,
                            "seed": episode_seed,
                            "session_id": client.memory_session_id,
                            "episode_id": memory_episode_id,
                            "control_step": steps,
                            "timestamp_seconds": expected_timestamp,
                            "action_noise_seed": action_noise_seed,
                            "action_noise_seed_echo": noise_echo,
                            **memory_metadata,
                        }
                        memoryvla_pcmb_queries.append(memoryvla_pcmb_query)
                    native_kv_query = None
                    if native_kv_enabled:
                        memory_metadata = reply_metadata.get("cross_cycle_memory")
                        if not isinstance(memory_metadata, dict):
                            raise RuntimeError("Native KV server did not return memory diagnostics")
                        if memory_metadata.get("session_id") != client.memory_session_id:
                            raise RuntimeError("Native KV server echoed a different session")
                        if memory_metadata.get("episode_id") != memory_episode_id:
                            raise RuntimeError("Native KV server echoed a different episode")
                        if int(memory_metadata.get("control_step", -1)) != steps:
                            raise RuntimeError("Native KV server echoed a different control step")
                        if bool(memory_metadata.get("reset")) != (steps == 0):
                            raise RuntimeError("Native KV server echoed a different reset state")
                        if memory_metadata.get("current_vlm_forward_calls") != 1:
                            raise RuntimeError("Native request must execute exactly one current VLM forward")
                        if memory_metadata.get("extra_history_vlm_forward_calls") != 0:
                            raise RuntimeError("Native history reuse executed an extra history VLM forward")
                        if noise_echo != action_noise_seed:
                            raise RuntimeError("Native KV server did not echo the requested action-noise seed")

                        history_cycles = getattr(args, "native_kv_history_cycles", None)
                        if memory_metadata.get("history_cycles") != history_cycles:
                            raise RuntimeError("Native KV server used a different history-cycle budget")
                        prior_groups = [
                            (capture_step, source_ids)
                            for capture_step, source_ids in native_kv_appended_by_step
                            if capture_step < steps
                        ]
                        if history_cycles is not None:
                            prior_groups = prior_groups[-history_cycles:] if history_cycles else []
                        expected_selected_steps = [capture_step for capture_step, _ in prior_groups]
                        expected_selected_ids = [
                            source_id for _, source_ids in prior_groups for source_id in source_ids
                        ]
                        actual_selected_steps = [
                            int(value) for value in memory_metadata.get("selected_capture_steps", [])
                        ]
                        actual_selected_ids = list(memory_metadata.get("selected_source_ids", []))
                        if actual_selected_steps != expected_selected_steps:
                            raise RuntimeError(
                                "Native history capture steps differ from the strictly prior bank: "
                                f"expected={expected_selected_steps}, actual={actual_selected_steps}"
                            )
                        if actual_selected_ids != expected_selected_ids:
                            raise RuntimeError(
                                "Native history source IDs differ from the selected bank blocks: "
                                f"expected={expected_selected_ids}, actual={actual_selected_ids}"
                            )
                        history_tokens = int(memory_metadata.get("history_tokens", -1))
                        if (expected_selected_ids and history_tokens <= 0) or (
                            not expected_selected_ids and history_tokens != 0
                        ):
                            raise RuntimeError("Native history token count disagrees with selected blocks")

                        current_source_ids = list(getattr(client, "last_source_ids", []))
                        if not current_source_ids:
                            raise RuntimeError("Native client did not expose current source tubelet IDs")
                        seen_source_ids = set(native_kv_all_source_ids)
                        expected_appended_ids = []
                        for source_id in current_source_ids:
                            if source_id not in seen_source_ids and source_id not in expected_appended_ids:
                                expected_appended_ids.append(source_id)
                        actual_appended_ids = list(memory_metadata.get("appended_source_ids", []))
                        if actual_appended_ids != expected_appended_ids:
                            raise RuntimeError(
                                "Native KV append IDs do not match the current video tubelets: "
                                f"expected={expected_appended_ids}, actual={actual_appended_ids}"
                            )
                        if int(memory_metadata.get("appended_blocks", -1)) != len(expected_appended_ids):
                            raise RuntimeError("Native KV appended-block count disagrees with append IDs")
                        if int(memory_metadata.get("deduplicated_blocks", -1)) != (
                            len(current_source_ids) - len(expected_appended_ids)
                        ):
                            raise RuntimeError("Native KV deduplication count disagrees with source IDs")
                        expected_stored_blocks = len(native_kv_all_source_ids) + len(expected_appended_ids)
                        if int(memory_metadata.get("stored_blocks", -1)) != expected_stored_blocks:
                            raise RuntimeError("Native KV stored-block count disagrees with the episode ledger")
                        bank_bytes = int(memory_metadata.get("bank_tensor_bytes", -1))
                        if bank_bytes < native_kv_last_bank_bytes:
                            raise RuntimeError("Native KV bank tensor bytes unexpectedly decreased")
                        bank_fingerprint = memory_metadata.get("bank_fingerprint")
                        if not bank_fingerprint or (
                            native_kv_bank_fingerprint is not None
                            and bank_fingerprint != native_kv_bank_fingerprint
                        ):
                            raise RuntimeError("Native KV bank fingerprint changed within an episode")

                        native_kv_query = {
                            "task": env_name,
                            "episode": episode,
                            "seed": episode_seed,
                            "episode_id": memory_episode_id,
                            "session_id": client.memory_session_id,
                            "action_noise_seed": action_noise_seed,
                            "action_noise_seed_echo": noise_echo,
                            "expected_selected_capture_steps": expected_selected_steps,
                            "expected_selected_source_ids": expected_selected_ids,
                            "expected_appended_source_ids": expected_appended_ids,
                            **memory_metadata,
                        }
                        native_kv_queries.append(native_kv_query)
                        if expected_appended_ids:
                            native_kv_appended_by_step.append((steps, expected_appended_ids))
                            native_kv_all_source_ids.extend(expected_appended_ids)
                        native_kv_last_bank_bytes = bank_bytes
                        native_kv_bank_fingerprint = bank_fingerprint
                    if geometry_mode:
                        branch_hash = reply_metadata.get("branch_sha256")
                        if not branch_hash or (geometry_queries and branch_hash != geometry_queries[0]["branch_sha256"]):
                            raise RuntimeError("Missing or inconsistent geometry branch identity")
                        geometry_queries.append(dict(step=steps, **reply_metadata))
                    selection = None
                    if args.adaptive_kv:
                        selection = getattr(client.client, "last_metadata", None)
                        if selection is not None:
                            memory_selections.append(selection)
                    if len(action_chunk) != args.action_chunk_length:
                        raise RuntimeError(
                            f"Model returned {len(action_chunk)} actions, but "
                            f"--action-chunk-length is {args.action_chunk_length}."
                        )
                    if cross_cycle_trace_path is not None:
                        executed_chunk = np.asarray(
                            action_chunk[: args.replan_steps], dtype=np.float32
                        )
                        finite_values = np.isfinite(executed_chunk)
                        finite_magnitudes = np.abs(executed_chunk[finite_values])
                        cross_cycle_query["action_chunk_finite"] = bool(finite_values.all())
                        cross_cycle_query["action_chunk_shape"] = list(executed_chunk.shape)
                        cross_cycle_query["action_chunk_max_abs"] = (
                            float(finite_magnitudes.max()) if finite_magnitudes.size else None
                        )
                        with cross_cycle_trace_path.open("a", encoding="utf-8") as trace_file:
                            trace_file.write(json.dumps(cross_cycle_query) + "\n")
                            trace_file.flush()
                        if not finite_values.all():
                            rollout_failure_reason = "non_finite_policy_action_chunk"
                            logging.error(
                                "Episode %s seed %s produced a non-finite cross-cycle action "
                                "chunk at step %s; recording rollout failure",
                                episode, episode_seed, steps,
                            )
                            break
                    if memoryvla_pcmb_trace_path is not None:
                        if memoryvla_pcmb_query is None:
                            raise RuntimeError("MemoryVLA PCMB trace has no audited response for this request")
                        executed_chunk = np.asarray(
                            action_chunk[: args.replan_steps], dtype=np.float32
                        )
                        finite_values = np.isfinite(executed_chunk)
                        finite_magnitudes = np.abs(executed_chunk[finite_values])
                        memoryvla_pcmb_query["action_chunk_finite"] = bool(finite_values.all())
                        memoryvla_pcmb_query["action_chunk_shape"] = list(executed_chunk.shape)
                        memoryvla_pcmb_query["action_chunk_max_abs"] = (
                            float(finite_magnitudes.max()) if finite_magnitudes.size else None
                        )
                        with memoryvla_pcmb_trace_path.open("a", encoding="utf-8") as trace_file:
                            trace_file.write(json.dumps(memoryvla_pcmb_query) + "\n")
                            trace_file.flush()
                        if not finite_values.all():
                            rollout_failure_reason = "non_finite_policy_action_chunk"
                            logging.error(
                                "Episode %s seed %s produced a non-finite PCMB action chunk at step %s",
                                episode, episode_seed, steps,
                            )
                            break
                    if native_kv_trace_path is not None:
                        if native_kv_query is None:
                            raise RuntimeError("Native KV trace has no audited response for this request")
                        executed_chunk = np.asarray(
                            action_chunk[: args.replan_steps], dtype=np.float32
                        )
                        finite_values = np.isfinite(executed_chunk)
                        finite_magnitudes = np.abs(executed_chunk[finite_values])
                        native_kv_query["action_chunk_finite"] = bool(finite_values.all())
                        native_kv_query["action_chunk_shape"] = list(executed_chunk.shape)
                        native_kv_query["action_chunk_max_abs"] = (
                            float(finite_magnitudes.max()) if finite_magnitudes.size else None
                        )
                        with native_kv_trace_path.open("a", encoding="utf-8") as trace_file:
                            trace_file.write(json.dumps(native_kv_query) + "\n")
                            trace_file.flush()
                        if not finite_values.all():
                            rollout_failure_reason = "non_finite_policy_action_chunk"
                            logging.error(
                                "Episode %s seed %s produced a non-finite native-KV action "
                                "chunk at step %s; recording rollout failure",
                                episode, episode_seed, steps,
                            )
                            break
                    if trace_path is not None:
                        executed_chunk = np.asarray(
                            action_chunk[: args.replan_steps], dtype=np.float32
                        )
                        finite_values = np.isfinite(executed_chunk)
                        finite_magnitudes = np.abs(executed_chunk[finite_values])
                        trace_record = {
                            "step": steps,
                            "replan_index": len(memory_selections) - 1,
                            "requested_k": None if selection is None else selection.get("requested_k"),
                            "selected_k": None if selection is None else selection.get("selected_k"),
                            "valid_k": None if selection is None else selection.get("valid_k"),
                            "selected_token_count": None if selection is None else selection.get("selected_token_count"),
                            "selected_offsets": None if selection is None else selection.get("selected_offsets"),
                            "fixed_k_override": None if selection is None else selection.get("fixed_k_override"),
                            "inference_seconds": None if selection is None else selection.get("inference_seconds"),
                            "peak_gpu_memory_bytes": None if selection is None else selection.get("peak_gpu_memory_bytes"),
                            "predicted_action_chunk_length": len(action_chunk),
                            "action_chunk_shape": list(executed_chunk.shape),
                            "action_chunk_finite": bool(finite_values.all()),
                            "action_chunk_max_abs": (
                                float(finite_magnitudes.max()) if finite_magnitudes.size else None
                            ),
                        }
                        with trace_path.open("a", encoding="utf-8") as trace_file:
                            trace_file.write(json.dumps(trace_record) + "\n")
                            trace_file.flush()
                        if not finite_values.all():
                            rollout_failure_reason = "non_finite_policy_action_chunk"
                            logging.error(
                                "Episode %s seed %s produced a non-finite action "
                                "chunk at step %s; recording rollout failure",
                                episode, episode_seed, steps,
                            )
                            break
                    action_plan.extend(action_chunk[: args.replan_steps])

                if rollout_failure_reason is not None:
                    break
                policy_action = np.asarray(action_plan.popleft(), dtype=np.float32)
                if not np.isfinite(policy_action).all():
                    rollout_failure_reason = "non_finite_policy_action"
                    logging.error(
                        "Episode %s seed %s produced a non-finite action at step %s; "
                        "recording rollout failure",
                        episode, episode_seed, steps,
                    )
                    break
                observation, _, done, truncated, info = env.step(convert_action(policy_action))
                steps += 1

                for key, image in collect_images(observation).items():
                    image_queues[key].append(image)
                    if use_candidate_history:
                        kv_image_queues[key].append(
                            resize_candidate_image(image, candidate_size)
                        )
                state_queue.append(observation_to_state(observation))

                success = bool(info.get("success", False))
                if task_success_diagnostic_path is not None and (
                    steps % args.replan_steps == 0 or success or done or truncated or steps >= horizon
                ):
                    latest_task_success_diagnostics = task_success_diagnostics(env, env_name)
                    if latest_task_success_diagnostics is not None:
                        with task_success_diagnostic_path.open("a", encoding="utf-8") as file:
                            file.write(json.dumps({
                                "episode": episode,
                                "seed": episode_seed,
                                "step": steps,
                                "phase": "post_env_step",
                                "reported_success": success,
                                "diagnostic_scope": "simulator_only_never_sent_to_policy",
                                "components": latest_task_success_diagnostics,
                            }) + "\n")
                            file.flush()
                if capture_video and (steps % args.video_stride == 0 or success or done or truncated):
                    video_frames.append(make_video_frame(observation))
                if success or done or truncated:
                    break

            record_policy_observation_frames_if_requested(env_name, episode_seed, observation, "final")
            status = "success" if success else "failure"
            if video_frames and (args.save_videos or (args.save_failure_videos and not success)):
                imageio.mimsave(
                    task_dir / f"episode_{episode:03d}_seed_{episode_seed}_{status}.mp4",
                    video_frames,
                    fps=args.video_fps,
                )

            episode_record = {
                "episode": episode,
                "global_episode_index": global_episode_index,
                "seed": episode_seed,
                "success": success,
                "steps": steps,
                "predicted_action_chunk_length": args.action_chunk_length,
                "executed_actions_per_replan": args.replan_steps,
                "action_noise_seed_protocol": "episode_seed*1000003+simulator_step",
                "action_noise_seeds": action_noise_seeds,
                "action_noise_seed_echoes": action_noise_seed_echoes,
                "action_noise_verified": bool(action_noise_seeds) and action_noise_seed_echoes == action_noise_seeds,
            }
            if initial_receipt_path is not None:
                episode_record["initial_observation_path"] = str(initial_receipt_path.resolve())
                episode_record["initial_observation_sha256"] = initial_receipt_sha256
            if task_success_diagnostic_path is not None:
                episode_record["task_success_diagnostics_path"] = str(task_success_diagnostic_path)
                episode_record["task_success_diagnostics_scope"] = "simulator_only_never_sent_to_policy"
                episode_record["final_task_success_diagnostics"] = latest_task_success_diagnostics
            if rollout_failure_reason is not None:
                episode_record["termination_reason"] = rollout_failure_reason
            if geometry_mode:
                episode_record["geometry_mode"] = geometry_mode
                episode_record["geometry_queries"] = geometry_queries
            if args.adaptive_kv:
                episode_record["memory_policy_queries"] = len(memory_selections)
                episode_record["mean_requested_k"] = float(np.mean([
                    row["requested_k"] for row in memory_selections
                ])) if memory_selections else None
                episode_record["mean_selected_k"] = float(np.mean([
                    row["selected_k"] for row in memory_selections
                ])) if memory_selections else None
            if cross_cycle_enabled:
                episode_record["cross_cycle_memory_session_id"] = getattr(
                    client, "memory_session_id", None
                )
                episode_record["cross_cycle_memory_episode_id"] = cross_cycle_episode_id
                episode_record["cross_cycle_memory_queries"] = cross_cycle_queries
                episode_record["cross_cycle_memory_trace_path"] = str(cross_cycle_trace_path)
                episode_record["cross_cycle_cache_hit_count"] = sum(
                    int(query["history_tokens"] > 0) for query in cross_cycle_queries
                )
                episode_record["cross_cycle_read_protocol_verified"] = True
            if memoryvla_pcmb_enabled:
                episode_record["memoryvla_pcmb_session_id"] = client.memory_session_id
                episode_record["memoryvla_pcmb_episode_id"] = memory_episode_id
                episode_record["memoryvla_pcmb_history_entries"] = getattr(
                    args, "memoryvla_pcmb_history_entries", None
                )
                episode_record["memoryvla_pcmb_queries"] = memoryvla_pcmb_queries
                episode_record["memoryvla_pcmb_trace_path"] = str(memoryvla_pcmb_trace_path)
                episode_record["memoryvla_pcmb_read_count"] = sum(
                    int(query["rows"][0]["history_entries_read"] > 0)
                    for query in memoryvla_pcmb_queries
                )
                episode_record["memoryvla_pcmb_read_protocol_verified"] = (
                    len(memoryvla_pcmb_queries) == len(action_noise_seeds)
                )
            if native_kv_enabled:
                episode_record["native_kv_session_id"] = client.memory_session_id
                episode_record["native_kv_episode_id"] = memory_episode_id
                episode_record["native_kv_history_cycles"] = getattr(
                    args, "native_kv_history_cycles", None
                )
                episode_record["native_kv_queries"] = native_kv_queries
                episode_record["native_kv_trace_path"] = str(native_kv_trace_path)
                episode_record["native_kv_history_read_count"] = sum(
                    int(query["history_tokens"] > 0) for query in native_kv_queries
                )
                episode_record["native_kv_read_protocol_verified"] = (
                    bool(native_kv_queries) and len(native_kv_queries) == len(action_noise_seeds)
                )
            episode_results.append(episode_record)
            successes = sum(int(item["success"]) for item in episode_results)
            stats = {
                "env_name": env_name,
                "split": args.split,
                "num_episodes": len(episode_results),
                "successes": successes,
                "success_rate": successes / len(episode_results),
                "horizon": horizon,
                "episodes": episode_results,
            }
            if write_task_stats:
                with (task_dir / "stats.json").open("w", encoding="utf-8") as file:
                    json.dump(stats, file, indent=2)

        return stats
    finally:
        env.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Xiaomi-Robotics-1 on RoboCasa365.")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--robot-type", default=ROBOT_TYPE)
    parser.add_argument("--server-addr", default="localhost")
    parser.add_argument("--server-port", type=int, default=10086)
    parser.add_argument("--split", choices=("pretrain", "target"), default="pretrain")
    parser.add_argument("--task-set", default="target50")
    parser.add_argument(
        "--task-name",
        action="append",
        default=None,
        help="Evaluate one task. Repeat this option to select multiple tasks.",
    )
    parser.add_argument("--max-tasks", type=int, default=None, help="Limit selected tasks for a smoke test.")
    parser.add_argument("--num-trials", type=int, default=50)
    parser.add_argument("--replan-steps", type=int, default=16)
    parser.add_argument(
        "--action-chunk-length",
        type=int,
        default=None,
        help="Number of actions sampled per policy call; defaults to --replan-steps.",
    )
    parser.add_argument("--obs-history", type=int, default=4)
    parser.add_argument("--obs-interval", type=int, default=2)
    parser.add_argument(
        "--memory-history",
        type=int,
        default=None,
        help="Memory-only history length; defaults to --obs-history.",
    )
    parser.add_argument(
        "--memory-interval",
        type=int,
        default=None,
        help="Memory-only history interval; defaults to --obs-interval.",
    )
    parser.add_argument(
        "--adaptive-kv",
        action="store_true",
        help="Append multiscale candidate frames and let the adaptive KV selector choose memory.",
    )
    parser.add_argument(
        "--cross-cycle-visual-kv",
        action="store_true",
        help="Use the session-aware task-free visual KV bank in the XR1 runtime server.",
    )
    parser.add_argument(
        "--cross-cycle-history-frames",
        type=int,
        default=1,
        help="Number of strictly prior observations to read; 0 is the K0 control.",
    )
    parser.add_argument(
        "--memoryvla-pcmb",
        action="store_true",
        help="Use the XR1 MemoryVLA PCMB online bank and its feature-memory audit contract.",
    )
    parser.add_argument(
        "--memoryvla-pcmb-history-entries",
        type=int,
        default=None,
        help=(
            "Read at most this many recent PCMB entries; 0 is a same-checkpoint current-only control, "
            "and omission reads the complete bounded bank."
        ),
    )
    parser.add_argument(
        "--native-vlm-kv",
        action="store_true",
        help="Use the native current-VLM visual-KV episode bank and its dedicated trace audit.",
    )
    parser.add_argument(
        "--native-kv-history-cycles",
        type=int,
        default=None,
        help="Native bank read budget in prior capture cycles; omit for all history, 0 for K0.",
    )
    parser.add_argument(
        "--cross-cycle-current-prompt-profile",
        choices=(CROSS_CYCLE_PROMPT_RELEASE_V1, CROSS_CYCLE_PROMPT_ATTEMPT003_LEGACY),
        default=CROSS_CYCLE_PROMPT_RELEASE_V1,
        help=(
            "Current VLM prompt/clock contract. Use the Attempt003 legacy profile only "
            "to evaluate checkpoints trained before release-style prompt/FPS parity edits."
        ),
    )
    parser.add_argument(
        "--kv-memory-offsets",
        type=int,
        nargs="+",
        default=list(DEFAULT_KV_MEMORY_OFFSETS),
        help="History ages in simulator steps, ordered oldest to newest.",
    )
    parser.add_argument("--kv-memory-image-size", type=int, default=DEFAULT_KV_MEMORY_IMAGE_SIZE)
    parser.add_argument("--require-action-noise-echo", action="store_true")
    parser.add_argument("--geometry-mode", choices=("current", "memory", "unaligned"))
    parser.add_argument("--geometry-offsets", type=int, nargs="+", default=list(DEFAULT_GEOMETRY_OFFSETS))
    parser.add_argument("--horizon", type=int, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--crop-ratio", type=float, default=0.95)
    parser.add_argument("--save-root-dir", default="eval_results/robocasa365")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--save-videos", action="store_true")
    parser.add_argument("--save-failure-videos", action="store_true")
    parser.add_argument(
        "--capture-task-diagnostics",
        action="store_true",
        help="Write simulator-only success-component traces for supported RoboCasa365 tasks.",
    )
    parser.add_argument("--video-stride", type=int, default=2)
    parser.add_argument("--video-fps", type=int, default=20)
    return parser.parse_args(argv)


def validate_args(args: argparse.Namespace) -> None:
    if not hasattr(args, "geometry_mode"):
        args.geometry_mode = None
    if not hasattr(args, "geometry_offsets"):
        args.geometry_offsets = list(DEFAULT_GEOMETRY_OFFSETS)
    if args.geometry_mode:
        if getattr(args, "adaptive_kv", False):
            raise ValueError("Geometry and adaptive KV are separate evaluation protocols")
        offsets = list(args.geometry_offsets)
        if not offsets or offsets[0] != 0 or offsets != sorted(set(offsets)):
            raise ValueError("Geometry offsets must start at 0 and increase strictly")
    if not hasattr(args, "adaptive_kv"):
        args.adaptive_kv = False
    if not hasattr(args, "cross_cycle_visual_kv"):
        args.cross_cycle_visual_kv = False
    if not hasattr(args, "cross_cycle_history_frames"):
        args.cross_cycle_history_frames = 1
    if not hasattr(args, "cross_cycle_current_prompt_profile"):
        args.cross_cycle_current_prompt_profile = CROSS_CYCLE_PROMPT_RELEASE_V1
    if not hasattr(args, "native_vlm_kv"):
        args.native_vlm_kv = False
    if not hasattr(args, "native_kv_history_cycles"):
        args.native_kv_history_cycles = None
    if not hasattr(args, "memoryvla_pcmb"):
        args.memoryvla_pcmb = False
    if not hasattr(args, "memoryvla_pcmb_history_entries"):
        args.memoryvla_pcmb_history_entries = None
    if not hasattr(args, "kv_memory_offsets"):
        args.kv_memory_offsets = list(DEFAULT_KV_MEMORY_OFFSETS)
    if not hasattr(args, "kv_memory_image_size"):
        args.kv_memory_image_size = DEFAULT_KV_MEMORY_IMAGE_SIZE
    if args.max_tasks is not None and args.max_tasks < 1:
        raise ValueError("--max-tasks must be at least 1")
    if args.num_trials < 1:
        raise ValueError("--num-trials must be at least 1")
    if args.replan_steps < 1:
        raise ValueError("--replan-steps must be at least 1")
    if args.action_chunk_length is None:
        args.action_chunk_length = args.replan_steps
    if args.action_chunk_length < 1:
        raise ValueError("--action-chunk-length must be at least 1")
    if args.action_chunk_length < args.replan_steps:
        raise ValueError("--action-chunk-length must be >= --replan-steps")
    if args.obs_history < 1 or args.obs_interval < 1:
        raise ValueError("--obs-history and --obs-interval must be at least 1")
    if getattr(args, "memory_history", None) is not None and args.memory_history < 1:
        raise ValueError("--memory-history must be at least 1")
    if getattr(args, "memory_interval", None) is not None and args.memory_interval < 1:
        raise ValueError("--memory-interval must be at least 1")
    if args.adaptive_kv:
        if len(args.kv_memory_offsets) != 16:
            raise ValueError("--adaptive-kv currently requires exactly 16 history offsets")
        if any(offset < 1 for offset in args.kv_memory_offsets):
            raise ValueError("KV history offsets must be positive")
        if any(left <= right for left, right in zip(args.kv_memory_offsets, args.kv_memory_offsets[1:])):
            raise ValueError("KV history offsets must be strictly decreasing (oldest to newest)")
        if args.kv_memory_image_size < 28:
            raise ValueError("--kv-memory-image-size must be at least 28")
    if args.cross_cycle_history_frames < 0:
        raise ValueError("--cross-cycle-history-frames must be non-negative")
    if (
        args.memoryvla_pcmb_history_entries is not None
        and args.memoryvla_pcmb_history_entries < 0
    ):
        raise ValueError("--memoryvla-pcmb-history-entries must be non-negative")
    if args.native_kv_history_cycles is not None and args.native_kv_history_cycles < 0:
        raise ValueError("--native-kv-history-cycles must be non-negative")
    if args.native_vlm_kv and args.cross_cycle_visual_kv:
        raise ValueError("Native and legacy neutral-history KV protocols are mutually exclusive")
    if args.memoryvla_pcmb and (args.native_vlm_kv or args.cross_cycle_visual_kv):
        raise ValueError("MemoryVLA PCMB uses a separate evaluator protocol")
    if args.memoryvla_pcmb_history_entries is not None and not args.memoryvla_pcmb:
        raise ValueError("--memoryvla-pcmb-history-entries requires --memoryvla-pcmb")
    if args.native_vlm_kv:
        if args.adaptive_kv or args.geometry_mode:
            raise ValueError("Native VLM KV is a standalone evaluation protocol")
        if args.robot_type != ROBOT_TYPE:
            raise ValueError("Native VLM KV supports the RoboCasa365 raw-state/action contract only")
        if args.cross_cycle_current_prompt_profile != CROSS_CYCLE_PROMPT_RELEASE_V1:
            raise ValueError("Native VLM KV requires the release current-prompt profile")
        if args.replan_steps != 16 or args.action_chunk_length != 16:
            raise ValueError("Native VLM KV requires predict16/execute16")
        if args.obs_history != 4 or args.obs_interval != 2:
            raise ValueError("Native VLM KV requires a four-frame current video at interval two")
        if abs(args.crop_ratio - 0.95) > 1e-8 or args.video_fps != 20:
            raise ValueError("Native VLM KV requires crop_ratio=0.95 and 20 FPS metadata")
    elif args.native_kv_history_cycles is not None:
        raise ValueError("--native-kv-history-cycles requires --native-vlm-kv")
    if args.memoryvla_pcmb:
        if args.adaptive_kv or args.geometry_mode:
            raise ValueError("MemoryVLA PCMB is a standalone evaluation protocol")
        if args.robot_type != ROBOT_TYPE:
            raise ValueError("MemoryVLA PCMB supports the RoboCasa365 raw-state/action contract only")
        if args.cross_cycle_current_prompt_profile != CROSS_CYCLE_PROMPT_RELEASE_V1:
            raise ValueError("MemoryVLA PCMB requires the release current-prompt profile")
        if args.replan_steps != 16 or args.action_chunk_length != 16:
            raise ValueError("MemoryVLA PCMB evaluation requires predict16/execute16")
        if args.obs_history != 4 or args.obs_interval != 2:
            raise ValueError("MemoryVLA PCMB evaluation requires four current frames at interval two")
        if abs(args.crop_ratio - 0.95) > 1e-8 or args.video_fps != 20:
            raise ValueError("MemoryVLA PCMB evaluation requires crop_ratio=0.95 and 20 FPS metadata")
    if args.cross_cycle_visual_kv:
        if args.adaptive_kv or args.geometry_mode:
            raise ValueError("Cross-cycle visual KV is a separate evaluation protocol")
        if args.cross_cycle_history_frames not in (0, 1):
            raise ValueError("the current candidate was trained with exactly one history observation")
        if args.replan_steps != 16 or args.action_chunk_length != 16:
            raise ValueError("cross-cycle fusion training is aligned to predict16/execute16")
        if args.obs_history != 4 or args.obs_interval != 2:
            raise ValueError("cross-cycle fusion training is aligned to 4-frame interval-2 current video")
        if abs(args.crop_ratio - 0.95) > 1e-8 or args.video_fps != 20:
            raise ValueError("cross-cycle fusion training uses crop_ratio=0.95 and 20 FPS metadata")
    elif args.cross_cycle_current_prompt_profile != CROSS_CYCLE_PROMPT_RELEASE_V1:
        raise ValueError("A cross-cycle current-prompt profile requires cross-cycle visual KV")
    if not 0 < args.crop_ratio <= 1:
        raise ValueError("--crop-ratio must be in (0, 1]")
    if args.video_stride < 1:
        raise ValueError("--video-stride must be at least 1")


def select_tasks(
    args: argparse.Namespace,
    task_set_registry: dict[str, Any],
) -> tuple[dict[str, int], list[str]]:
    if args.task_set not in task_set_registry:
        choices = ", ".join(sorted(task_set_registry))
        raise KeyError(f"Unknown task set {args.task_set!r}. Available task sets: {choices}")

    all_tasks = list(task_set_registry[args.task_set])
    task_to_index = {task: index for index, task in enumerate(all_tasks)}
    selected_tasks = list(args.task_name) if args.task_name else all_tasks
    unknown_tasks = [task for task in selected_tasks if task not in task_to_index]
    if unknown_tasks:
        raise KeyError(f"Tasks are not in {args.task_set!r}: {unknown_tasks}")
    if len(selected_tasks) != len(set(selected_tasks)):
        raise ValueError("--task-name must not select the same task more than once")
    if args.max_tasks is not None:
        selected_tasks = selected_tasks[: args.max_tasks]
    return task_to_index, selected_tasks


def build_summary(
    args: argparse.Namespace,
    task_stats: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    num_episodes = sum(stats["num_episodes"] for stats in task_stats.values())
    successes = sum(stats["successes"] for stats in task_stats.values())
    success_rates = [stats["success_rate"] for stats in task_stats.values()]
    return {
        "model_path": args.model_path,
        "robot_type": args.robot_type,
        "split": args.split,
        "task_set": args.task_set,
        "num_tasks": len(task_stats),
        "num_episodes": num_episodes,
        "successes": successes,
        "episode_success_rate": successes / num_episodes if num_episodes else None,
        "mean_task_success_rate": float(np.mean(success_rates)) if success_rates else None,
        "replan_steps": args.replan_steps,
        "action_chunk_length": args.action_chunk_length,
        "obs_history": args.obs_history,
        "obs_interval": args.obs_interval,
        "memory_history": getattr(args, "memory_history", None) or args.obs_history,
        "memory_interval": getattr(args, "memory_interval", None) or args.obs_interval,
        "adaptive_kv": args.adaptive_kv,
        "native_vlm_kv": bool(getattr(args, "native_vlm_kv", False)),
        "native_kv_history_cycles": (
            getattr(args, "native_kv_history_cycles", None)
            if getattr(args, "native_vlm_kv", False) else None
        ),
        "cross_cycle_visual_kv": bool(getattr(args, "cross_cycle_visual_kv", False)),
        "cross_cycle_history_frames": (
            int(args.cross_cycle_history_frames)
            if getattr(args, "cross_cycle_visual_kv", False) else None
        ),
        "cross_cycle_current_prompt_profile": (
            str(args.cross_cycle_current_prompt_profile)
            if getattr(args, "cross_cycle_visual_kv", False) else None
        ),
        "memoryvla_pcmb": bool(getattr(args, "memoryvla_pcmb", False)),
        "memoryvla_pcmb_history_entries": (
            getattr(args, "memoryvla_pcmb_history_entries", None)
            if getattr(args, "memoryvla_pcmb", False) else None
        ),
        "cross_cycle_current_video_processor_clock": (
            "fallback_24fps_no_video_metadata"
            if getattr(args, "cross_cycle_visual_kv", False)
            and args.cross_cycle_current_prompt_profile == CROSS_CYCLE_PROMPT_ATTEMPT003_LEGACY
            else (
                f"source_{args.video_fps:g}fps_metadata"
                if getattr(args, "cross_cycle_visual_kv", False) else None
            )
        ),
        "geometry_mode": getattr(args, "geometry_mode", None),
        "geometry_offsets": args.geometry_offsets if getattr(args, "geometry_mode", None) else None,
        "kv_memory_offsets": args.kv_memory_offsets if args.adaptive_kv else None,
        "kv_memory_image_size": args.kv_memory_image_size if args.adaptive_kv else None,
        "capture_task_diagnostics": bool(getattr(args, "capture_task_diagnostics", False)),
        "task_diagnostics_scope": (
            "simulator_only_never_sent_to_policy"
            if getattr(args, "capture_task_diagnostics", False)
            else None
        ),
        "tasks": task_stats,
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()
    validate_args(args)

    import gymnasium as gym
    import robocasa  # noqa: F401
    from robocasa.utils.dataset_registry import TASK_SET_REGISTRY
    from robocasa.utils.dataset_registry_utils import get_task_horizon
    from robocasa.utils.env_utils import convert_action

    task_to_index, selected_tasks = select_tasks(args, TASK_SET_REGISTRY)

    run_id = args.run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    output_dir = Path(args.save_root_dir) / run_id
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.info("Writing evaluation outputs to %s", output_dir)

    client = create_eval_client(args, args.server_addr, args.server_port)
    task_stats = {}
    try:
        for env_name in selected_tasks:
            task_stats[env_name] = evaluate_task(
                env_name=env_name,
                task_index=task_to_index[env_name],
                args=args,
                client=client,
                gym=gym,
                get_task_horizon=get_task_horizon,
                convert_action=convert_action,
                output_dir=output_dir,
            )
    finally:
        client.close()

    summary = build_summary(args, task_stats)
    summary_path = output_dir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    logging.info("Wrote summary to %s", summary_path)
    logging.info(
        "Success rate: %.2f%% (%d/%d)",
        100.0 * summary["episode_success_rate"],
        summary["successes"],
        summary["num_episodes"],
    )


if __name__ == "__main__":
    main()
