"""Known empty RGB evidence falls back; calibration errors remain fatal."""
import unittest
import torch
from types import SimpleNamespace
from unittest.mock import patch
from motionttt.data.local_episodes import _make_local_task, _require_masked_evidence
from motionttt.data.episodes import InsufficientObservations
class MaskedEvidenceFailure(unittest.TestCase):
 def invoke(self):
  return _make_local_task(None,None,SimpleNamespace(pixel_margin=2),None,None,None,None,None,None,[],0)
 def test_missing_person_is_insufficient_evidence(self):
  with patch('motionttt.data.local_episodes.extract_local',side_effect=ValueError('No permitted person was detected; dense correspondences cannot be fabricated')):
   with self.assertRaises(InsufficientObservations):self.invoke()
 def test_unknown_contract_error_is_not_swallowed(self):
  with patch('motionttt.data.local_episodes.extract_local',side_effect=ValueError('Camera or 595-point topology differs from RGB input')):
   with self.assertRaisesRegex(ValueError,'Camera or 595-point topology'):self.invoke()
class FreshDenseEvidenceFailure(unittest.TestCase):
 def context(self, confidence):
  return SimpleNamespace(allowed=torch.ones(2,3,dtype=torch.bool),
   confidence=torch.tensor(confidence,dtype=torch.float32).reshape(2,3),
   uv=torch.zeros(2,3,2),frame_valid=torch.ones(2,dtype=torch.bool))
 def test_permissions_and_features_cannot_replace_fresh_points(self):
  c=self.context([0]*6)
  with self.assertRaisesRegex(InsufficientObservations,'0 points'):
   _require_masked_evidence(c,4)
 def test_only_permitted_finite_valid_frame_points_count(self):
  c=self.context([1]*6);c.allowed[0,0]=False;c.uv[0,1,0]=float('nan');c.frame_valid[1]=False
  with self.assertRaisesRegex(InsufficientObservations,'1 points'):
   _require_masked_evidence(c,2)
 def test_sufficient_fresh_evidence_passes(self):
  _require_masked_evidence(self.context([1,1,0,1,1,0]),4)
if __name__=='__main__':unittest.main()

