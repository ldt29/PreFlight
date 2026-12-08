"""Allowlisted public sensor receipts; never exposes evaluator/opaque fields."""
import hashlib
from pathlib import Path
import numpy as np
from core import CAMERAS, STATE_KEYS


def write(directory, obs, candidate, *, step, clip_m, instruction):
    from xr1_waypoint_runtime import observation_id
    from xr1_relative_edit import candidate_hash
    if type(step) is not int or step < 0:
        raise ValueError('invalid sensor receipt step')
    payload={key:np.array(obs[key],copy=True) for key in (*CAMERAS.values(),*STATE_KEYS)}
    for key in CAMERAS.values():
        if obs.get(key+'_depth') is not None:
            payload[key+'_depth']=np.array(obs[key+'_depth'],copy=True)
    payload['native_candidate']=np.asarray(candidate,dtype=np.float32).copy()
    payload['camera_clip_m']=np.asarray(clip_m,dtype=np.float64)
    payload['instruction']=np.asarray(instruction)
    payload['control_step']=np.asarray(step,dtype=np.int64)
    # Candidate validation is unchanged; raw invalid depth is deliberately kept.
    cid=candidate_hash(payload['native_candidate'])
    oid=observation_id({key:payload[key] for key in CAMERAS.values()},step)
    root=Path(directory)/'rgbd_sensor_inputs';root.mkdir(exist_ok=True)
    path=root/f'{step:06d}.npz'
    with path.open('xb') as f:np.savez_compressed(f,**payload)
    arrays={key:{'dtype':str(value.dtype),'shape':list(value.shape),
                 'raw_sha256':hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()}
            for key,value in payload.items()}
    from xr1_rgbd_sensor_interface import additional_wide_depths
    _,wide_metadata=additional_wide_depths({side:payload.get(key+'_depth') for side,key in CAMERAS.items()},clip_m)
    return {'file':str(path.relative_to(directory)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'observation_ref':oid,'candidate_ref':cid,'arrays':arrays,
            'wide_depth_metadata':wide_metadata,
            'scope':'Policy-visible RGB, native camera depth, robot state, instruction/calibration and unexecuted candidate only; no evaluator/object/reward/success inputs.'}
