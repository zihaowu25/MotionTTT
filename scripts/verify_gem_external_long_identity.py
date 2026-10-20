"""Check native/custom diffusion equivalence on an actual complete video."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import torch
from motionttt.experiments.gem.external import EXTERNAL,jobs,load_input
from motionttt.experiments.gem.runtime import OUT,write,config,sha,precision
from motionttt.backbones.gem.adapter import GEMAdapter
from motionttt.experiments.gem.inference import forbid_labels


def main():
    precision();chosen=None
    with forbid_labels():
        for job in jobs('known_full'):
            ep,receipt=load_input(job)
            if ep is not None:
                chosen=job;break
        if chosen is None:
            write(EXTERNAL/'long_identity.json',dict(passed=None,status='not_executed_no_usable_whole_video',
                all_whole_video_inputs_unavailable=True,source_sha256=sha(__file__)))
            return
        a=GEMAdapter(config());role=ep['final']
        with torch.no_grad():
            native=a.native_raw(role);custom=a.sample(role,None)
        error=float((native['pred_x']-custom['pred_x']).abs().max())
        if error>1e-5:raise ValueError(f'Whole-video native/custom mismatch: {error}')
        write(EXTERNAL/'long_identity.json',dict(passed=True,status='actual_whole_video_checked',
            id=chosen['id'],frames=len(ep['frame_ids']),native_custom_max_abs=error,
            label_reads=False,source_sha256=sha(__file__),input_sha256=sha(EXTERNAL/'inputs/known_full'/chosen['id']/'receipt.json')))
        a.close()


if __name__=='__main__':main()
