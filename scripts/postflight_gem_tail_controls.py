"""Independent postflight for the sealed short GENMO tail-control experiment."""

import hashlib
import json
import math
import subprocess
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "assets/runs/gem_tail_controls_v1"
BASE = ROOT / "assets/runs/gem_ttt_v1"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    plan = read(RUN / "plan.json")
    plan_sha = sha(RUN / "plan.json")
    assert plan_sha == read(RUN / "summary.json")["plan_sha"]
    assert plan["source_sha"] == sha(ROOT / "scripts/gem_tail_controls.py")
    assert read(RUN / "smoke.json")["zero_step_equal"] is True
    assert read(RUN / "inference_verified.json")["complete"] is True
    assert read(RUN / "evaluation_verified.json")["complete"] is True
    assert read(RUN / "render_verified.json")["complete"] is True

    process_files = sorted((RUN / "processes").glob("*.json"))
    assert len(process_files) == 21
    for path in process_files:
        assert read(path)["exit_code"] == 0, path

    checked = 0
    capped_steps = 0
    capped_cases = 0
    for name, config in plan["configurations"].items():
        for ident in plan["evaluation_ids"]:
            pred = RUN / "predictions" / name / ident / "body.npz"
            inf = read(RUN / "inference" / name / (ident + ".json"))
            ev = read(RUN / "evaluation" / name / (ident + ".json"))
            assert inf["binding"]["plan_sha"] == plan_sha
            assert inf["binding"]["config"] == config
            assert inf["labels_read"] is False and ev["labels_read"] is False
            assert ev["labels_loaded_for_offline_evaluation"] is True
            assert inf["status"] == "complete" and inf["fallback"] is None
            assert ev["fallback"] is None
            assert sha(pred) == inf["prediction"]["prediction_sha256"]
            assert ev["prediction"]["prediction_sha256"] == sha(pred)
            assert inf["root_roundoff_m"] <= 1e-6
            with np.load(pred, allow_pickle=False) as z, np.load(
                BASE / "predictions/g0" / ident / "body.npz", allow_pickle=False
            ) as g0:
                assert np.array_equal(z["root_world"], g0["root_world"])
                assert len(z["frame_ids"]) > 0
                assert np.array_equal(z["frame_ids"], g0["frame_ids"])
                for key in z.files:
                    if np.issubdtype(z[key].dtype, np.number):
                        assert np.isfinite(z[key]).all(), (name, ident, key)
            for key in ("pve_h_mm", "pve_clear_mm", "pve_all_mm", "boundary_velocity_mm_s"):
                assert math.isfinite(ev["metrics"][key])
            if name == "meta_capw":
                n = sum(bool(t.get("cap_applied")) for t in inf["trace"])
                capped_steps += n
                capped_cases += int(n > 0)
            checked += 1

    visual_ids = read(RUN / "visual/selection.json")["ids"]
    assert visual_ids == plan["visual_ids"] and len(visual_ids) == 5
    media_count = 0
    video_frames = {}
    for ident in visual_ids:
        folder = RUN / "visual" / ident
        manifest = read(folder / "manifest.json")
        assert manifest["id"] == ident and manifest["frames"] == 120
        assert len(manifest["media"]) == 20
        for path, digest in manifest["media"].items():
            assert sha(Path(path)) == digest, path
            media_count += 1
        video = folder / "paired.mp4"
        completed = subprocess.run(
            ["ffmpeg", "-nostdin", "-v", "error", "-i", str(video), "-f", "null", "-"],
            capture_output=True, text=True, check=True,
        )
        assert not completed.stderr.strip(), completed.stderr
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames",
             "-show_entries", "stream=nb_read_frames", "-of", "default=nokey=1:noprint_wrappers=1", str(video)],
            capture_output=True, text=True, check=True,
        )
        assert int(probe.stdout.strip()) == 120
        video_frames[ident] = 120

    receipt = {
        "complete": True,
        "plan_sha": plan_sha,
        "prediction_count": checked,
        "evaluation_count": checked,
        "process_count": len(process_files),
        "media_count": media_count,
        "fully_decoded_videos": video_frames,
        "cap_cases": capped_cases,
        "cap_steps": capped_steps,
        "source_sha": plan["source_sha"],
        "checkpoint_sha": plan["meta_checkpoint_sha"],
        "labels_in_online_inference": False,
        "all_root_trajectories_exactly_frozen": True,
    }
    path = RUN / "numerical_postflight.json"
    path.write_text(json.dumps(receipt, sort_keys=True, indent=2) + "\n")
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
