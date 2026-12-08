import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from agp_flow_adapter import sample_agp_actions

class CoreZeroTest(unittest.TestCase):
 def test_native_sampler_returns_candidate_without_guided_call(self):
  candidate=object()
  def forbidden(*args,**kwargs): raise AssertionError('guided sampler ran at zero')
  with patch.dict(sys.modules, {'pi05_guided_sampler':SimpleNamespace(sample_actions_guided=forbidden)}):
   result=sample_agp_actions(None,None,None,noise=None,candidate=candidate,guide={'observation_id':'o','stage_guard':{'ok':True}},arm='left',horizon=1,policy_dt=.04,state=None,q01=None,q99=None,base=None,tcp_offset=None,fk=None,chain=None,strength=0.,expected_observation_id='o')
  self.assertIs(result,candidate)
 def test_guided_call_retains_seed_noise_and_arm(self):
  calls=[]
  def sampler(*a,**k): calls.append((a,k)); return 'guided'
  with patch.dict(sys.modules, {'pi05_guided_sampler':SimpleNamespace(sample_actions_guided=sampler)}), patch('agp_flow_adapter.validate_reference', return_value='positions'), patch('agp_flow_adapter.make_agp_flow_cost', return_value='cost'), patch('agp_flow_adapter.merge_selected_arm', return_value='merged') as merge:
   result=sample_agp_actions('model','key','observation',noise='noise',candidate='candidate',guide={'observation_id':'o','stage_guard':{'ok':True}},arm='left',horizon=1,policy_dt=.04,state=None,q01=None,q99=None,base=None,tcp_offset=None,fk=None,chain=None,strength=.5,expected_observation_id='o')
  self.assertEqual(result,'merged');self.assertEqual(calls[0][0],('model','key','observation'));self.assertEqual(calls[0][1]['noise'],'noise');self.assertEqual(calls[0][1]['guidance_strength'],.5);merge.assert_called_once_with('candidate','guided',arm='left',horizon=1)
 def test_observation_guard_remains_enforced(self):
  with patch.dict(sys.modules, {'pi05_guided_sampler':SimpleNamespace(sample_actions_guided=lambda *a,**k: None)}):
   with self.assertRaises(ValueError):
    sample_agp_actions(None,None,None,noise=None,candidate=object(),guide={'observation_id':'other','stage_guard':{'ok':True}},arm='left',horizon=1,policy_dt=.04,state=None,q01=None,q99=None,base=None,tcp_offset=None,fk=None,chain=None,strength=0.,expected_observation_id='o')
