"""Repeatable bounded integration acceptance; mathematical data, no benefit claim."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from motionttt.paths import ProjectPaths
from motionttt.runtime import resolve_path, sha256_file
from motionttt.data.clip_dataset import ClipDataset
from motionttt.evaluation.protocol import EvaluationProtocol, evaluation_case, paired_comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths")
    parser.add_argument("--output-dir", default="{assets_root}/runs/implementation_acceptance")
    args = parser.parse_args()
    paths = ProjectPaths.load(args.paths)
    root = paths.project_root
    output = resolve_path(args.output_dir, paths)
    if output.exists():
        raise FileExistsError("Use a fresh output directory to preserve previous evidence")
    output.mkdir(parents=True)
    commands = []
    started = time.perf_counter()

    def run(name, argv):
        log = output / (name + ".log")
        before = time.perf_counter()
        with log.open("w") as stream:
            result = subprocess.run([sys.executable, *map(str, argv)], cwd=root,
                                    stdout=stream, stderr=subprocess.STDOUT)
        commands.append({"name": name, "arguments": list(map(str, argv)),
                         "exit_code": result.returncode,
                         "seconds": time.perf_counter() - before, "log": str(log)})
        (output / "commands.json").write_text(json.dumps(commands, indent=2) + "\n")
        print(json.dumps(commands[-1]), flush=True)
        if result.returncode:
            raise RuntimeError(name + " failed; inspect " + str(log))

    paths_args = ["--paths", args.paths] if args.paths else []
    run("unit_tests", ["-m", "unittest", "discover", "-s", "tests", "-v"])
    manifest = paths.dataset("MotionTTT-debug/prepared/synthetic_v2/manifests/clips.jsonl")
    config = root / "configs/experiments/debug.json"
    if not manifest.exists():
        raise FileNotFoundError("Prepare synthetic_debug v2 before acceptance")
    dataset = ClipDataset(manifest, split="validation", load_labels=False, allow_diagnostic=True)
    clip_id = dataset.rows[0]["clip_id"]
    obs, _, _ = dataset[0]
    run("cache_bank", ["scripts/cache_proposals.py", "--config", config, "--manifest", manifest,
                       "--device", "cpu", "--debug", "--limit", "2",
                       "--output", output / "task_bank.json", *paths_args])
    common = ["scripts/train_motion_module.py", "--config", config, "--manifest", manifest,
              "--device", "cpu", "--debug", *paths_args]
    warmup = output / "warmup"
    run("warmup_3", [*common, "--stage", "warmup", "--steps", "3", "--output-dir", warmup])
    # Both paths start from exactly the same completed optimizer boundary.
    run("resume_4", [*common, "--stage", "warmup", "--steps", "4",
                     "--resume", warmup / "checkpoint.pt", "--output-dir", output / "resume_a"])
    run("resume_repeat_4", [*common, "--stage", "warmup", "--steps", "4",
                            "--resume", warmup / "checkpoint.pt", "--output-dir", output / "resume_b"])
    left = torch.load(output / "resume_a/checkpoint.pt", map_location="cpu", weights_only=True)
    right = torch.load(output / "resume_b/checkpoint.pt", map_location="cpu", weights_only=True)
    exact_resume = all(torch.equal(left["model"][k], right["model"][k]) for k in left["model"])
    if not exact_resume:
        raise AssertionError("Repeated exact resume model states differ")
    meta = output / "meta"
    run("meta_inner1", [*common, "--stage", "meta", "--steps", "2",
                        "--initialize-from", warmup / "checkpoint.pt", "--output-dir", meta])
    config3 = json.loads(config.read_text())
    config3["training"]["inner_steps"] = 3
    config3_path = output / "debug_inner3.json"
    config3_path.write_text(json.dumps(config3, indent=2) + "\n")
    common3 = list(common)
    common3[common3.index(config)] = config3_path
    run("meta_inner3", [*common3, "--stage", "meta", "--steps", "2",
                        "--initialize-from", warmup / "checkpoint.pt", "--output-dir", output / "meta_inner3"])
    controls = {
        "frozen": ["--baseline"],
        "warmup_static": ["--checkpoint", warmup / "checkpoint.pt", "--static"],
        "warmup_ttt": ["--checkpoint", warmup / "checkpoint.pt"],
        "meta_static": ["--checkpoint", meta / "checkpoint.pt", "--static"],
        "meta_ttt": ["--checkpoint", meta / "checkpoint.pt"],
    }
    records = {}
    mask_reference = None
    for name, flags in controls.items():
        target = output / "predictions" / name
        run(name, ["scripts/reconstruct_video.py", "--config", config, "--manifest", manifest,
                   "--clip-id", clip_id, "--device", "cpu", "--debug", "--output-dir", target,
                   *flags, *paths_args])
        run(name + "_evaluation", ["scripts/evaluate_motion.py", "--manifest", manifest,
                                   "--clip-id", clip_id, "--prediction", target / "motion.npz",
                                   "--debug", "--output", target / "evaluation.json", *paths_args])
        with np.load(target / "motion.npz", allow_pickle=False) as data:
            masks = {key: data[key].copy() for key in
                     ("frame_ids", "observed_mask", "deployment_missing", "reserved_check")}
            for key in ("mesh_world", "centered_mesh", "root_world", "root_step"):
                if not np.isfinite(data[key]).all():
                    raise AssertionError("Nonfinite exported motion")
        if mask_reference is None:
            mask_reference = masks
        elif any(not np.array_equal(mask_reference[k], masks[k]) for k in masks):
            raise AssertionError("Control observations/masks/frame identities differ")
        metadata = json.loads((target / "metadata.json").read_text())["metadata"]
        if metadata["gt_labels_read"]:
            raise AssertionError("Inference reports label access")
        adaptation = json.loads((target / "adaptation.json").read_text())
        for entry in adaptation["trace"]:
            for key in ("self_loss", "gradient_norm", "clipped_gradient_norm", "relative_weight_distance"):
                if key in entry and not np.isfinite(entry[key]):
                    raise AssertionError("Nonfinite adaptation diagnostic: " + key)
        records[name] = {"metrics": json.loads((target / "evaluation.json").read_text())["metrics"],
                         "metadata": metadata,
                         "adaptation": adaptation}
    for stage in ("warmup", "meta"):
        if records[stage + "_ttt"]["adaptation"]["selected_step"] == 0:
            with np.load(output / "predictions" / (stage + "_static") / "motion.npz") as left, \
                 np.load(output / "predictions" / (stage + "_ttt") / "motion.npz") as right:
                if any(not np.array_equal(left[k], right[k]) for k in
                       ("centered_mesh", "root_step", "root_world", "mesh_world")):
                    raise AssertionError("W0 fallback differs from its static control")

    window_records = {}
    window_masks = None
    for name, flags in {
        "window_frozen": ["--baseline"],
        "window_static": ["--checkpoint", meta / "checkpoint.pt", "--static"],
        "window_ttt": ["--checkpoint", meta / "checkpoint.pt"],
    }.items():
        target = output / "predictions" / name
        run(name, ["scripts/reconstruct_video.py", "--config", config, "--manifest", manifest,
                   "--clip-id", clip_id, "--device", "cpu", "--debug", "--output-dir", target,
                   "--window-length", "16", "--window-overlap", "8", *flags, *paths_args])
        run(name + "_evaluation", ["scripts/evaluate_motion.py", "--manifest", manifest,
                                   "--clip-id", clip_id, "--prediction", target / "motion.npz",
                                   "--debug", "--output", target / "evaluation.json", *paths_args])
        with np.load(target / "motion.npz", allow_pickle=False) as data:
            current = {key: data[key].copy() for key in
                       ("observed_mask", "deployment_missing", "reserved_check")}
        if window_masks is None:
            window_masks = current
        elif any(not np.array_equal(window_masks[k], current[k]) for k in current):
            raise AssertionError("Window controls changed deployment/reserved masks")
        metadata = json.loads((target / "metadata.json").read_text())["metadata"]
        if metadata["gt_labels_read"] or metadata["windowed"]["global_root_integration_count"] != 1:
            raise AssertionError("Window input/integration invariant failed")
        window_records[name] = {"metadata": metadata,
                                "adaptation": json.loads((target / "adaptation.json").read_text()),
                                "metrics": json.loads((target / "evaluation.json").read_text())["metrics"]}
    if len({r["metadata"]["proposal_cache_key"] for r in window_records.values()}) != 1:
        raise AssertionError("Window controls changed their frozen final base")

    digest = hashlib.sha256()
    for key in sorted(mask_reference):
        digest.update(key.encode())
        digest.update(mask_reference[key].tobytes())
    for key in ("K", "T_camera_from_world", "uv", "confidence"):
        digest.update(getattr(obs, key).numpy().tobytes())
    digest.update(json.dumps(records["frozen"]["metadata"]["provider_fingerprint"], sort_keys=True).encode())
    condition = digest.hexdigest()
    pairs = {}
    for stage in ("warmup", "meta"):
        static, adapted = records[stage + "_static"], records[stage + "_ttt"]
        for name in ("proposal_cache_key", "sampler_seed", "provider_fingerprint", "protocol"):
            if static["metadata"][name] != adapted["metadata"][name]:
                raise AssertionError("Control provenance mismatch: " + name)
        protocol = EvaluationProtocol(
            name="synthetic_debug_" + stage, camera_protocol="analytic_fixed_pinhole",
            observation_protocol="synthetic_math", mask_source="synthetic_debug",
            sampler_seed=int(config3["seed"]), mask_seed=int(config3["seed"]),
            backbone_provenance=static["metadata"]["provider_fingerprint"], diagnostic_only=True)
        cases = [evaluation_case(obs, row["metrics"], protocol, condition,
                                row["metadata"]["timings"]["total_seconds_before_export"])
                 for row in (static, adapted)]
        pairs[stage] = paired_comparison([cases[0]], [cases[1]], bootstrap_samples=0)
    report = {"accepted": True, "diagnostic_only": True, "method_benefit_evaluated": False,
              "manifest_sha256": sha256_file(manifest), "clip_id": clip_id,
              "exact_resume_repeated": exact_resume, "shared_condition_hash": condition,
              "controls": records, "window_controls": window_records,
              "paired_reports": pairs, "commands": commands,
              "seconds": time.perf_counter() - started}
    (output / "acceptance.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"accepted": True, "report": str(output / "acceptance.json")}), flush=True)


if __name__ == "__main__":
    main()
