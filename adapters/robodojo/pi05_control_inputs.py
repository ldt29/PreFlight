"""Ablate structured intervention feedback; share observational perception.

All reviewers may receive current proprioception, raw observation history and
the common observation-derived identity/grasp/target tracker. No-feedback means
no supplied executed-command/intervention record or quantitative consequence
record; it does not mean an open-loop agent deprived of past observations.
"""
import copy
MODES=('baseline','observation_guidance','candidate_no_feedback','agent')
_OUTCOME_KEYS=('feedback','joint_observation_comparison','memory','attempt_history','observed_relative_motion','redetected_geometry_hypothesis','intervention_ledger')
def review_inputs(request,mode):
 if mode not in MODES or mode=='baseline':raise ValueError('agent control mode required')
 result=dict(request)
 if mode!='agent':
  feedback=request.get('feedback')
  if isinstance(feedback,dict):
   # These are CURRENT policy observations, not the previous issued command.
   current={k:copy.deepcopy(feedback[k]) for k in ('joint_state','bimanual_joint_observation','camera_sha256') if k in feedback}
   if current:result['current_observation']=current
  for key in _OUTCOME_KEYS:result.pop(key,None)
 if mode=='observation_guidance':
  result.pop('candidate_horizon',None)
  if 'action_geometry' in result:
   geometry=dict(result['action_geometry']);geometry.pop('candidate_tcp_end_base_m',None);result['action_geometry']=geometry
 result['candidate_information_available']=mode!='observation_guidance'
 result['intervention_feedback_available']=mode=='agent'
 return result
