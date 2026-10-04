import unittest,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from prepare_recovery_bank import unavailable_training_record,validate_unavailable_training_record
class UnavailableTrainingInput(unittest.TestCase):
 def record(self,split='train'):
  row=dict(split=split,clip_id='clip',candidate_id='candidate',observations_sha256='obs')
  return unavailable_training_record(row,'task','side',.5,42,'config','no evidence',1.)
 def test_training_failure_is_explicit_without_fake_bank_or_labels(self):
  r=self.record();validate_unavailable_training_record(r)
  self.assertIsNone(r['path']);self.assertFalse(r['labels_read']);self.assertFalse(r['adaptation_eligible'])
 def test_validation_and_test_cannot_be_silently_excluded(self):
  for split in ['validation','test']:
   with self.assertRaisesRegex(ValueError,'evaluation condition'):self.record(split)
  r=self.record();r['split']='test'
  with self.assertRaises(ValueError):validate_unavailable_training_record(r)
if __name__=='__main__':unittest.main()
