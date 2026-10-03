"""Forward-only oracle BEDLAM conversion/adapter QA, with no optimizer or adaptation."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motionttt.contracts import PermittedContext, MotionProposal, MaskedTask, MotionPrediction
from motionttt.paths import ProjectPaths
from motionttt.data.clip_dataset import ClipDataset, load_motion_labels
from motionttt.data.manifests import canonical_hash, sha256_file
from motionttt.evaluation.metrics import evaluate_prediction
from motionttt.models.motion_refiner import AdapterConfig, MotionRefiner


def fixed_depth_observation_proposal(obs, depth=5.0):
    """Observation-only numerical fixture; not a human reconstruction backbone.

    Uses permitted oracle 2D points, temporal interpolation, a fixed depth plane,
    and the principal point for a vertex without any permitted observation.
    """
    uv = obs.uv.detach().cpu().numpy().copy()
    times = obs.timestamps.detach().cpu().numpy()
    visible = obs.reliable_visible.detach().cpu().numpy()
    k = obs.K.detach().cpu().numpy()
    for vertex in range(uv.shape[1]):
        keep = visible[:, vertex]
        if keep.any():
            for coordinate in range(2):
                uv[:, vertex, coordinate] = np.interp(times, times[keep], uv[keep, vertex, coordinate])
        else:
            uv[:, vertex] = k[:, :2, 2]
    pixel = torch.cat((torch.from_numpy(uv).to(obs.uv), torch.ones_like(obs.uv[..., :1])), -1)
    rays = pixel @ torch.linalg.inv(obs.K).transpose(-1, -2)
    camera = rays * (depth / rays[..., 2:])
    inv = torch.linalg.inv(obs.T_camera_from_world)
    world = camera @ inv[:, :3, :3].transpose(-1, -2) + inv[:, None, :3, 3]
    return MotionProposal.from_world_mesh(world, obs.root_weights).detached()


def state_sha256(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paths")
    parser.add_argument("--manifest", default="BEDLAM/diagnostics/oracle_projection_v1/manifests/clips.jsonl")
    parser.add_argument("--report-path", default="diagnostics/oracle_body_pipeline_checks.json")
    parser.add_argument("--parts-path", default="topology/declared_body_parts.json")
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    paths = ProjectPaths.load(args.paths)
    manifest = paths.dataset(args.manifest)
    dataset = ClipDataset(manifest, split="unassigned", load_labels=False, allow_diagnostic=True)
    if not 1 <= len(dataset) <= 2:
        raise ValueError("Forward-only oracle diagnostics support only 1..2 short clips")
    torch.set_num_threads(4); torch.manual_seed(args.seed)
    partition_path = paths.asset(args.parts_path)
    parts = json.loads(partition_path.read_text())["vertex_to_part"]
    model = MotionRefiner(AdapterConfig(num_vertices=595, width=args.width, feature_dim=0, temporal_layers=2),
                          vertex_to_part=torch.tensor(parts)).eval()
    before = state_sha256(model)
    checks = []
    output_dir = paths.asset("diagnostics/oracle_forward_outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    for index in range(len(dataset)):
        obs, offline_labels, row = dataset[index]
        if offline_labels is not None:
            raise AssertionError("Forward dataset must not load labels")
        if obs.metadata.get("protocol") != "oracle_projection_diagnostic":
            raise ValueError("This entry accepts explicitly oracle BEDLAM geometry diagnostics only")
        if obs.metadata.get("dataset") != "BEDLAM_oracle_projection_diagnostic":
            raise ValueError("Diagnostic source provenance mismatch")
        if row.get("training_ready") or row.get("optimization_debug_ready") or not row.get("diagnostic_only"):
            raise ValueError("Oracle diagnostic cannot claim any training readiness")
        allowed = obs.reliable_visible & obs.frame_valid[:, None]
        context = PermittedContext(
            torch.where(allowed[..., None], obs.uv, torch.zeros_like(obs.uv)),
            torch.where(allowed, obs.confidence, torch.zeros_like(obs.confidence)), allowed,
            obs.K, obs.T_camera_from_world, obs.image_size, obs.timestamps, obs.frame_ids,
            obs.frame_valid, obs.root_weights, joint_regressor=obs.joint_regressor).validate()
        proposal = fixed_depth_observation_proposal(obs)
        task = MaskedTask(proposal, context,
                          canonical_hash({"obs": row["observations_sha256"], "allowed": allowed.tolist(),
                                          "fixture": "fixed_depth5m"}),
                          "oracle_projection_diagnostic_forward_only").validate()
        started = time.perf_counter()
        with torch.no_grad():
            prediction = model(task, W=model.initial_fast_weights(detach=True))
        elapsed = time.perf_counter() - started
        for tensor in (prediction.mesh_world, prediction.root_world, prediction.root_step,
                       prediction.centered_mesh, prediction.joints_world):
            if not bool(torch.isfinite(tensor).all()):
                raise ValueError("Nonfinite adapter forward output")
        # Labels are opened only after the observation-only model forward ends.
        labels = load_motion_labels(row["labels"], obs.frame_ids)
        baseline = MotionPrediction(proposal.centered_mesh, proposal.root_step, proposal.root_world(),
                                    proposal.mesh_world(),
                                    torch.einsum("jn,tnc->tjc", obs.joint_regressor, proposal.mesh_world()))
        hidden, visible = ~allowed & obs.frame_valid[:, None], allowed
        reference_metrics = evaluate_prediction(baseline, labels, obs, hidden, visible)
        forward_metrics = evaluate_prediction(prediction, labels, obs, hidden, visible)
        output = output_dir / (row["gender"] + "_prediction.npz")
        np.savez_compressed(output, mesh_world=prediction.mesh_world.numpy(),
                            root_world=prediction.root_world.numpy(), root_step=prediction.root_step.numpy(),
                            joints_world=prediction.joints_world.numpy(), timestamps=obs.timestamps.numpy(),
                            frame_ids=obs.frame_ids.numpy(), protocol=np.asarray("oracle_projection_diagnostic"),
                            diagnostic_only=np.asarray(True))
        checks.append({"clip_id": obs.clip_id, "gender": row["gender"], "frame_ids": obs.frame_ids.tolist(),
                       "timestamps_seconds": obs.timestamps.tolist(),
                       "mesh_shape": list(prediction.mesh_world.shape),
                       "joints_shape": list(prediction.joints_world.shape),
                       "visible_points": int(allowed.sum()), "hidden_points": int(hidden.sum()),
                       "model_forward_seconds": elapsed, "label_free_forward": True,
                       "all_outputs_finite": True, "reference_fixture_metrics": reference_metrics,
                       "random_static_refiner_metrics": forward_metrics,
                       "prediction_path": str(output), "prediction_sha256": sha256_file(output)})
    after = state_sha256(model)
    if before != after:
        raise ValueError("Forward-only check mutated model state")
    try:
        ClipDataset(manifest, split="train", allow_diagnostic=True)
        raise AssertionError("Oracle diagnostic entered a train split")
    except ValueError:
        train_rejected = True
    report = {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(), "server": "kml-gpu-vt3", "device": "cpu",
        "manifest": str(manifest), "manifest_sha256": sha256_file(manifest),
        "parts_sha256": sha256_file(partition_path), "model_state_sha256_before": before,
        "model_state_sha256_after": after, "model_state_unchanged": True,
        "model_configuration": {"num_vertices": 595, "width": args.width, "temporal_layers": 2, "feature_dim": 0},
        "provider": "observation_only_fixed_depth5m_fixture_not_reconstruction_backbone",
        "refiner": "random_static_initialization_only", "label_free_forward": True,
        "labels_used_only_for_offline_evaluation": True, "optimizer_created": False,
        "optimization_steps": 0, "adaptation_steps": 0, "train_split_rejected": train_rejected,
        "training_ready": False, "diagnostic_only": True, "method_benefit_evidence": False,
        "GT_projection_is_oracle_not_detector": True,
        "metrics_are_contract_checks_not_reconstruction_quality": True,
        "source_files_sha256": {f: sha256_file(paths.project_root / f) for f in (
            "motionttt/data/preparation.py", "scripts/prepare_data.py", "scripts/check_oracle_data_pipeline.py",
            "motionttt/evaluation/metrics.py", "motionttt/models/motion_refiner.py")},
        "checks": checks}
    output = paths.asset(args.report_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
