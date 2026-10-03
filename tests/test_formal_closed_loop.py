"""Readiness and paired evaluation gates must reject incomplete evidence."""
import importlib.util,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
def module(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/'scripts'/file)
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result
review=module('formal_review','review_formal_dataset.py')
summary=module('formal_summary','summarize_recovery.py')
class ClosedLoopGates(unittest.TestCase):
    def test_numeric_gate_does_not_release_visual_readiness(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);asset=root/'assets';(asset/'visual_audit').mkdir(parents=True)
            (asset/'visual_audit/plan.json').write_text('{}')
            report=root/'review.json';report.write_text(json.dumps({'approved':True,'review_kind':'automatic_three_frame_geometric_correspondence'}))
            with patch.object(review,'ASSET',asset):
                with self.assertRaisesRegex(ValueError,'Explicit visual acceptance'):
                    review.release(report)
            self.assertFalse((root/'manifests/readiness.json').exists())
    def test_missing_baseline_prevents_paired_summary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);folder=root/'acceptance/test/meta_ttt/condition';folder.mkdir(parents=True)
            (folder/'metrics.json').write_text(json.dumps({'task_id':'condition','control':'meta_ttt'}))
            with self.assertRaisesRegex(ValueError,'Incomplete or duplicate'):
                summary.summarize(root,'test',{},[{'task_id':'condition','split':'test'}])
if __name__=='__main__':unittest.main()
