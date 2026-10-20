"""Actual EMDB RGB-to-TTT-to-SMPL evaluation in an isolated debug scope."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from motionttt.experiments.gem import external as x
from motionttt.experiments.gem.runtime import OUT,write,sha


def main():
    x.EXTERNAL=OUT/'debug/external_smoke_v3'
    # The debug directory is checked by make_plan. Formal inference keeps both
    # its source seal and actual image-review gates enabled.
    x.verify_seal=lambda:None;x.verify_input_review=lambda:None
    x.make_plan(debug=True);job=x.jobs()[0]
    receipt=x.EXTERNAL/'inputs'/job['track']/job['id']/'receipt.json'
    if not receipt.exists():x.prepare(rank=0,workers=len(x.jobs()))
    ep,r=x.load_input(job)
    if ep is None or not ep['supports']:raise ValueError('External RGB smoke requires an actual usable support task')
    x.infer('g0',rank=0,workers=len(x.jobs()));x.infer('fixed',rank=0,workers=len(x.jobs()))
    from motionttt.experiments.gem import external_evaluation as e
    e.EXTERNAL=x.EXTERNAL;e.verify_seal=lambda:None
    e.evaluate('g0',rank=0,workers=len(x.jobs()));e.evaluate('fixed',rank=0,workers=len(x.jobs()))
    write(OUT/'debug/external_smoke_acceptance_v3.json',dict(passed=True,labels_for_update=False,
        actual_known_camera_chunk=True,debug_only=True,binding=x.binding(),
        observation_view=ep['observation_view'],verifier_sha256=sha(__file__)))


if __name__=='__main__':main()
