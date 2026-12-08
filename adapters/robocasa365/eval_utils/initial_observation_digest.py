"""Hash only released-policy observations; no environment access or actions."""
import hashlib
import json
import numpy as np

CAMERAS = ("video.robot0_agentview_left", "video.robot0_agentview_right", "video.robot0_eye_in_hand")
STATE = ("state.end_effector_position_relative", "state.end_effector_rotation_relative",
         "state.gripper_qpos", "state.base_position", "state.base_rotation")
KEYS = CAMERAS + STATE


def digest_observation(obs):
    """Describe exact arrays at reset. Equality is not proof of full scene identity."""
    records = {}
    for key in KEYS:
        value = np.asarray(obs[key])
        if value.dtype.hasobject or value.dtype.fields is not None or value.dtype.kind not in "biuf":
            raise ValueError("unsupported observation dtype")
        if not np.isfinite(value).all():
            raise ValueError("non-finite observation")
        array = np.ascontiguousarray(value)
        records[key] = {"dtype": array.dtype.str, "shape": list(array.shape),
                        "sha256": hashlib.sha256(array.tobytes()).hexdigest()}
    canonical = json.dumps(records, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {"version": 1, "fields": records, "sha256": hashlib.sha256(canonical).hexdigest(),
            "scope": "Exact exposed observation arrays only; no proof of full scene equivalence."}


def compare(left, right):
    if not isinstance(left, dict) or not isinstance(right, dict):
        raise ValueError("two observation receipts are required")
    for receipt in (left, right):
        fields=receipt.get("fields")
        if receipt.get("version") != 1 or not isinstance(fields,dict) or set(fields) != set(KEYS):
            raise ValueError("invalid receipt fields")
        for value in fields.values():
            if (not isinstance(value,dict) or set(value)!={"dtype","shape","sha256"} or
                not isinstance(value["dtype"],str) or not isinstance(value["shape"],list) or
                any(type(x) is not int or x<0 for x in value["shape"]) or
                not isinstance(value["sha256"],str) or len(value["sha256"])!=64 or
                any(c not in "0123456789abcdef" for c in value["sha256"])):
                raise ValueError("invalid observation field")
        encoded=json.dumps(fields,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        if hashlib.sha256(encoded).hexdigest()!=receipt.get("sha256"):
            raise ValueError("invalid receipt digest")
    changed = [key for key in KEYS if left["fields"][key] != right["fields"][key]]
    return {"observations_identical": not changed, "different_fields": changed,
            "scope": "Only recorded policy observations; identity of unseen state is not established."}


def episode_receipt(task, seed, arm, obs):
    """Bind a reset observation to a specific task, seed and arm."""
    if not isinstance(task,str) or not task or not task.isidentifier():
        raise ValueError("invalid task")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("invalid seed")
    if arm not in ("H", "XR1"):
        raise ValueError("invalid arm")
    payload={"version":1,"task":task,"seed":seed,"arm":arm,"observation":digest_observation(obs)}
    encoded=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
    return {**payload,"receipt_sha256":hashlib.sha256(encoded).hexdigest()}


def compare_episodes(first, second):
    """Compare only the same task and seed, with one receipt from each arm."""
    required={"version","task","seed","arm","observation","receipt_sha256"}
    for item in (first,second):
        if not isinstance(item,dict) or set(item)!=required or type(item["version"]) is not int or item["version"]!=1:
            raise ValueError("invalid episode receipt")
        if (not isinstance(item["task"],str) or not item["task"].isidentifier() or
            type(item["seed"]) is not int or not 0 <= item["seed"] < 2**32 or
            item["arm"] not in ("H","XR1")):
            raise ValueError("invalid episode identity")
        payload={k:v for k,v in item.items() if k!="receipt_sha256"}
        encoded=json.dumps(payload,sort_keys=True,separators=(",",":"),allow_nan=False).encode()
        if hashlib.sha256(encoded).hexdigest()!=item["receipt_sha256"]:
            raise ValueError("invalid episode receipt digest")
    if (first["task"]!=second["task"] or first["seed"]!=second["seed"] or
        {first["arm"],second["arm"]}!={"H","XR1"}):
        raise ValueError("episode task, seed or arm mismatch")
    return compare(first["observation"],second["observation"])
