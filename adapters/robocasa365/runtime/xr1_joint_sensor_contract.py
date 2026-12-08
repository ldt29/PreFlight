"""Narrow contract for RoboCasa's declared robot proprioception observable.

The Gym converter currently omits these signals. This module is not wired to
runtime: live sensor availability, Panda joint order and kinematic calibration
must be verified before any planner can consume it.
"""
import numpy as np


def select_public_joint_sensors(observation):
    if not isinstance(observation, dict):
        return {'status': 'unavailable', 'reason': 'observation_not_mapping'}
    try:
        position = np.asarray(observation['robot0_joint_pos'], dtype=np.float64)
        velocity = np.asarray(observation['robot0_joint_vel'], dtype=np.float64)
    except (KeyError, TypeError, ValueError):
        return {'status': 'unavailable', 'reason': 'joint_sensor_missing_or_invalid'}
    if position.shape != (7,) or velocity.shape != (7,) or not np.isfinite(position).all() or not np.isfinite(velocity).all():
        return {'status': 'unavailable', 'reason': 'joint_sensor_invalid_shape_or_finiteness'}
    return {'status': 'observed_unverified_mapping', 'position_rad': position.copy(),
            'velocity_rad_s': velocity.copy(), 'joint_order_verified': False,
            'scope': 'declared robot proprioception only; no IK, scene, collision, or joint-order certificate'}


def extend_robot_mapping(mapped, observation):
    """Return a new converter mapping with the two allowlisted proprio signals.

    Intended for an explicitly versioned converter used equally in both arms;
    it is not installed by this module and does not change the VLA state vector.
    Missing/invalid sensors fail instead of introducing fake joint values.
    """
    if not isinstance(mapped,dict):
        raise ValueError('mapped_observation_not_mapping')
    keys=('body.robot_joint_position','body.robot_joint_velocity')
    if any(k in mapped for k in keys):
        raise ValueError('joint_mapping_key_collision')
    sensors=select_public_joint_sensors(observation)
    if sensors['status']!='observed_unverified_mapping':
        raise ValueError(sensors['reason'])
    result=dict(mapped)
    result[keys[0]]=sensors['position_rad'].astype(np.float32)
    result[keys[1]]=sensors['velocity_rad_s'].astype(np.float32)
    return result


def instrument_converter(base_class):
    """Return an isolated converter subclass; caller must opt in per process."""
    original=base_class.map_obs
    class InstrumentedConverter(base_class):
        @classmethod
        def map_obs(cls, raw):
            return extend_robot_mapping(original(raw),raw)
    return InstrumentedConverter


def proprioception_record(observation, step):
    """Capture only joint, EE, gripper and base proprioception for FK audit."""
    if type(step) is not int or step < 0:raise ValueError('invalid_step')
    fields={'position_rad':('state.robot_joint_position',7),
            'velocity_rad_s':('state.robot_joint_velocity',7),
            'ee_base_m':('state.end_effector_position_relative',3),
            'ee_quat_xyzw_base':('state.end_effector_rotation_relative',4),
            'gripper_qpos':('state.gripper_qpos',2),
            'base_position':('state.base_position',3),
            'base_quat_xyzw':('state.base_rotation',4)}
    out={'step':step,'scope':'public robot proprioception only; joint order and FK mapping unverified'}
    for name,(key,size) in fields.items():
        value=np.asarray(observation[key],dtype=float)
        if value.shape!=(size,) or not np.isfinite(value).all():raise ValueError('invalid_robot_proprioception')
        out[name]=value.tolist()
    return out
