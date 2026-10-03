"""Known empty RGB evidence falls back; calibration errors remain fatal."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from motionttt.data.local_episodes import _make_local_task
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
if __name__=='__main__':unittest.main()
