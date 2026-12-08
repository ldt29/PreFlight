"""Explicit simulation-only guidance admission; not a motion-safety checker."""
import os


def admit_guidance(context, metadata):
    if os.environ.get('MG_XR1_SIM_ONLY_GUIDANCE') == '1':
        return {'admitted': True, 'reason': 'simulation_only_no_independent_motion_checker',
                'scope': 'simulation only; no independent IK reachability or observed-scene collision check'}
    return {'admitted': False, 'reason': 'reachability_collision_checker_unavailable',
            'scope': 'guided sample blocked; original VLA candidate is not certified safe'}
