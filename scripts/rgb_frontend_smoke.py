"""Real pixels and frozen checkpoints; explicit uncalibrated-camera debug only."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time
import traceback

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import av
import numpy as np
import torch
from motionttt.backbones.external_rgb_extractor import factory, preflight, _sha
from motionttt.data.clip_dataset import save_observation_bundle


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",default="configs/experiments/rgb_demo_debug.json")
    args=parser.parse_args()
    cfg=json.loads(Path(args.config).read_text())
    report_path=Path(cfg["assets_root"])/"diagnostics/rgb_frontend_smoke.json"
    report={"diagnostic_only":True,"training_eligible":False,"labels_loaded":False,
            "camera_source":cfg["camera_source"],"real_rgb_extraction_verified":False,
            "config":str(Path(args.config).resolve())}
    start=time.monotonic()
    try:
        report["preflight"]=preflight(cfg)
        frontend=factory(cfg)
        source=Path(cfg["upstream_root"])/"data/dance.mp4"
        frames=[]
        with av.open(str(source)) as c:
            for i,f in enumerate(c.decode(c.streams.video[0])):
                if i>=3:break
                frames.append(f.to_ndarray(format="rgb24"))
        with np.load(cfg["camera_file"],allow_pickle=False) as camera:
            calibration={"K":torch.from_numpy(camera["K"][:3].copy()),
                         "image_size":torch.from_numpy(camera["image_size"][:3].copy()),
                         "frame_ids":torch.arange(3),"frame_valid":torch.ones(3,dtype=torch.bool),
                         "allowed_mask":torch.ones(3,595,dtype=torch.bool)}
        rgb=torch.from_numpy(np.stack(frames))
        initial=frontend.plugin(rgb,calibration)
        masked=rgb.clone();masked[1]=0
        cal=dict(calibration);cal["allowed_mask"]=cal["allowed_mask"].clone();cal["allowed_mask"][1]=False
        repeated=frontend.plugin(masked,cal)
        assert initial.features is not None and repeated.features is not None
        assert torch.isfinite(initial.features).all() and torch.isfinite(repeated.features).all()
        assert not repeated.reliable_visible[1].any()
        assert torch.count_nonzero(repeated.uv[1])==0 and torch.count_nonzero(repeated.confidence[1])==0
        assert torch.count_nonzero(repeated.features[1])==0
        report["three_frame_api"]={"uv_shape":list(initial.uv.shape),"feature_shape":list(initial.features.shape),
                                  "visible_counts":initial.reliable_visible.sum(-1).tolist(),
                                  "masked_visible_counts":repeated.reliable_visible.sum(-1).tolist(),
                                  "masked_frame_absence_verified":True}
        obs=frontend.extract_video(source)
        output=Path(cfg["frame_root"]).parent/"observations/dance_prefix12.npz"
        save_observation_bundle(obs,output,overwrite=True)
        allowed=obs.reliable_visible.clone();forced=torch.zeros_like(allowed)
        forced[3]=True;allowed[3]=False
        masked_obs=frontend.masked_extractor.extract(obs,allowed,forced_missing=forced,seed=11)
        assert not masked_obs.reliable_visible[3].any()
        assert torch.count_nonzero(masked_obs.features[3])==0
        masked_output=output.parent/"dance_prefix12_masked_frame3.npz"
        save_observation_bundle(masked_obs,masked_output,overwrite=True)
        report.update(real_rgb_extraction_verified=True,masked_reextract_verified=True,
                      observation=str(output),observations_sha256=_sha(output),
                      masked_observation=str(masked_output),masked_observations_sha256=_sha(masked_output),
                      frame_count=len(obs.frame_ids),visible_counts=obs.reliable_visible.sum(-1).tolist(),
                      feature_shape=list(obs.features.shape),gpu=torch.cuda.get_device_name(),
                      peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                      checkpoint_verification=frontend.plugin.weight_verification,
                      timestamps=obs.timestamps.tolist(),
                      masked_extractor_fingerprint=frontend.masked_extractor.fingerprint())
        manifest=output.parent.parent/"manifests/frontend_debug.json"
        manifest.parent.mkdir(parents=True,exist_ok=True)
        manifest.write_text(json.dumps(report,indent=2)+"\n")
        print(json.dumps({key:report[key] for key in ["observation","frame_count","visible_counts","feature_shape","peak_allocated_gib"]}),flush=True)
    except Exception as error:
        report["failure"]={"type":type(error).__name__,"message":str(error),"traceback":traceback.format_exc()}
        raise
    finally:
        report["elapsed_seconds"]=time.monotonic()-start
        report_path.parent.mkdir(parents=True,exist_ok=True)
        report_path.write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":main()
