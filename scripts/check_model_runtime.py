"""Single idle GPU full meta-gradient and test adaptation at real tensor shape."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from motionttt.paths import ProjectPaths
from motionttt.runtime import select_device, resolve_path, sha256_file
from motionttt.workflow import model_from_config, build_from_observations, loss_configs
from motionttt.data.clip_dataset import ClipDataset
from motionttt.backbones.external_mesh_provider import SyntheticMathProvider
from motionttt.training.loops import TrainingConfig, meta_objective
from motionttt.inference.adaptation import AdaptationConfig, adapt_episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paths")
    parser.add_argument("--output", default="{assets_root}/diagnostics/model_runtime_checks.json")
    args = parser.parse_args()
    paths = ProjectPaths.load(args.paths)
    torch.set_num_threads(4)
    torch.manual_seed(20261003)
    manifest = paths.dataset("MotionTTT-debug/prepared/large_shape_v1/manifests/clips.jsonl")
    dataset = ClipDataset(manifest, split="train", load_labels=True, allow_diagnostic=True)
    obs, labels, _ = dataset[0]
    config = json.loads((paths.project_root / "configs/experiments/debug.json").read_text())
    config["model"].update(num_vertices=595, width=256, temporal_layers=2)
    config["parts_path"] = "{dataset_root}/MotionTTT-debug/prepared/large_shape_v1/metadata/body_parts.json"
    config["episode"].update(support_seconds=[0.5, 1.0], check_seconds=0.25,
                             deployment_seconds=0.25, mask_mode="temporal")
    config["training"]["inner_steps"] = 3
    # Interpolation is built on CPU. No real RGB, body assets or released features.
    episode = build_from_observations(obs, labels, SyntheticMathProvider(), config,
                                      paths, None, 20261003)
    device = select_device("cuda")
    model = model_from_config(config, paths, device)
    episode = episode.to(device)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    recovery, supervision = loss_configs(config)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    loss, stats = meta_objective(episode, model, TrainingConfig(inner_steps=3, inner_lr=0.5),
                                recovery, supervision)
    loss.backward()
    torch.cuda.synchronize()
    meta_seconds = time.perf_counter() - started
    meta_memory = torch.cuda.max_memory_allocated() / 2**30
    grads = {name: {"finite": bool(torch.isfinite(p.grad).all()),
                    "norm": float(p.grad.norm())} for name, p in model.named_parameters()
             if p.grad is not None}
    if not grads or not all(v["finite"] for v in grads.values()):
        raise FloatingPointError("Nonfinite full meta gradients")
    if not all(grads["fast." + k]["norm"] > 0 for k in ("gate", "value", "out")):
        raise AssertionError("Meta gradient did not reach fast initialization")
    model.zero_grad(set_to_none=True)
    # Drop the graph before the independent inference measurement.
    del loss
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    result = adapt_episode(episode, model, AdaptationConfig(
        test_steps=3, test_lr=0.5, task_batch_size=2, check_steps=(1, 3)), recovery)
    torch.cuda.synchronize()
    adaptation_seconds = time.perf_counter() - started
    unchanged = all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    if not unchanged:
        raise AssertionError("Inference mutated persistent model state")
    report = {"accepted": True, "diagnostic_only": True, "method_benefit_evaluated": False,
              "protocol": "synthetic_math_real_shape", "shape": {"T": 120, "N": 595, "width": 256,
                 "support_tasks": len(episode.support), "meta_inner_steps": 3},
              "manifest_sha256": sha256_file(manifest),
              "gpu_name": torch.cuda.get_device_name(), "gpu_uuid": __import__("os").environ["CUDA_VISIBLE_DEVICES"],
              "meta": {"seconds": meta_seconds, "peak_allocated_gib": meta_memory, "stats": stats,
                       "gradients": grads, "all_finite": True},
              "adaptation": {"seconds": adaptation_seconds,
                             "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                             "selected_step": result.selected_step, "fallback": result.fallback,
                             "initial_score": result.initial_score, "best_score": result.best_score,
                             "trace": result.trace, "persistent_state_unchanged": unchanged}}
    target = resolve_path(args.output, paths)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
