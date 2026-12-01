"""Build a label-free GENMO episode by re-extracting evidence from masked RGB."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from motionttt.config import load_config
from motionttt.storage import atomic_output
from motionttt.ttt.episodic import AdaptationFailure
from .adapter import upstream_workdir
from .api import Backend
from .conditioning import GEMFrontend, PARTS, joint_hits, support_raster
from .raster import load_mask


def select_part(reliable, timestamps):
    fps = 1.0 / np.median(np.diff(timestamps))
    intervals = []
    for name, ids in PARTS.items():
        missing = ~reliable[:, ids].all(1)
        padded = np.r_[False, missing, False]
        edges = np.flatnonzero(padded[1:] != padded[:-1])
        run = max((b - a for a, b in zip(edges[::2], edges[1::2])), default=0)
        intervals.append((run, missing.mean(), name))
    run, _, name = max(intervals)
    return name, float(np.clip(run / fps, 0.25, 2.0)), fps


def prepare_inputs(evidence, calibration, raster):
    from demo_smpl_hpe import assemble_data
    from gem.utils.geo_transform import compute_cam_angvel

    kp = evidence["kp2d"].clone()
    reliable = (kp[..., 2].numpy() > 0.55) & ~joint_hits(kp[..., :2].numpy(), raster)
    kp[..., 2][~torch.from_numpy(reliable)] = 0
    rotation = calibration["T_camera_from_world"][:, :3, :3]
    data = assemble_data(
        kp,
        evidence["bbx_xys"],
        calibration["K"],
        compute_cam_angvel(rotation, padding_last=True),
        torch.zeros(len(kp), 3),
        rotation,
        evidence["f_imgseq"],
        torch.ones(len(kp), dtype=torch.bool),
        False,
    )
    return data, reliable


def load_frames(paths):
    frames = []
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f"Cannot decode frame {path}")
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    if len(frames) < 2 or any(frame.shape != frames[0].shape for frame in frames):
        raise ValueError("Expected at least two RGB frames of identical size")
    return np.stack(frames)


def prepare(config, input_path, output, supports=2, device="cuda"):
    if supports < 1:
        raise ValueError("Expected at least one requested support")
    if config["backbone"] != "genmo":
        raise ValueError("Choose the GENMO configuration for this preparation command")
    if Path(output).exists():
        raise FileExistsError(output)
    input_path = Path(input_path)
    row = json.loads(input_path.read_text())
    directory = input_path.parent
    # Sequence entries may be absolute, or relative to the manifest.
    frames = load_frames(directory / frame for frame in row["frames"])
    with np.load(directory / row["camera"], allow_pickle=False) as data:
        calibration = {
            k: torch.tensor(data[k], dtype=torch.float32) for k in ("K", "T_camera_from_world")
        }
        if not np.issubdtype(data["frame_ids"].dtype, np.integer):
            raise ValueError("Frame identifiers must be integers")
        frame_ids = torch.tensor(data["frame_ids"], dtype=torch.long)
        timestamps = torch.from_numpy(data["timestamps"].copy())
    frame_count = len(frames)
    if (
        calibration["K"].shape != (frame_count, 3, 3)
        or calibration["T_camera_from_world"].shape != (frame_count, 4, 4)
        or frame_ids.shape != (frame_count,)
        or timestamps.shape != (frame_count,)
        or not torch.isfinite(timestamps).all()
        or not (timestamps.diff() > 0).all()
        or not (frame_ids.diff() > 0).all()
        or not all(x.isfinite().all() for x in calibration.values())
    ):
        raise ValueError("Camera, timestamps and frame identifiers must match RGB frames")
    with np.load(directory / row["target_observations"], allow_pickle=False) as data:
        uv, allowed = data["uv"], data["allowed"].astype(bool)
    if uv.ndim != 3 or uv.shape != (*allowed.shape, 2) or len(uv) != frame_count:
        raise ValueError("Target association hints require matching [T, P, 2] and [T, P] arrays")
    deployment = (
        load_mask(directory / row["deployment_mask"])
        if row.get("deployment_mask")
        else np.zeros(frames.shape[:3], dtype=bool)
    )
    if deployment.shape != frames.shape[:3]:
        raise ValueError("Deployment mask and RGB frames must agree")
    allowed &= np.isfinite(uv).all(-1)
    allowed &= (uv >= 0).all(-1) & (uv < np.array([frames.shape[2], frames.shape[1]])).all(-1)
    allowed &= ~joint_hits(uv, deployment)
    seed = int(row.get("seed", 11)) % (2**31)
    deployed = frames.copy()
    deployed[deployment] = 0

    backend = Backend(config, device)
    try:
        with upstream_workdir(backend.adapter.root):
            paths = config["paths"]
            frontend = GEMFrontend(
                backend.adapter.root,
                *(paths[k] for k in ("detector_checkpoint", "pose_checkpoint", "image_checkpoint")),
            )
            evidence = frontend.extract(deployed, uv, allowed)
            data, reliable = prepare_inputs(evidence, calibration, deployment)
            final = backend.adapter.prepare_role(data, calibration, seed + 3000)
            part, duration, fps = select_part(reliable, timestamps.numpy())
            observations = evidence["kp2d"].numpy()
            prepared = []
            fallback = None
            info = {"image_shape": frames.shape[1:3], "bbx_xys": evidence["bbx_xys"]}
            for i in range(supports):
                try:
                    mask, target, _ = support_raster(
                        observations, reliable, info, duration, fps, seed + 1000 + i * 997, part
                    )
                    combined = deployment | mask
                    rgb = deployed.copy()
                    rgb[mask] = 0
                    hints = reliable & ~joint_hits(observations[..., :2], mask)
                    fresh = frontend.extract(rgb, observations[..., :2], hints)
                    data, fresh_visible = prepare_inputs(fresh, calibration, combined)
                    anchors = hints & fresh_visible
                    if (target.any(1) & ~anchors.any(1)).any():
                        raise AdaptationFailure("Masked support lost all anchors in a target frame")
                    role = backend.adapter.prepare_role(data, calibration, seed + 1000 + i)
                    prepared.append(
                        dict(
                            role=role,
                            target_mask=torch.from_numpy(target),
                            anchors=torch.from_numpy(anchors),
                        )
                    )
                except AdaptationFailure as exc:
                    fallback = str(exc)
                    prepared.clear()
                    break
        episode = dict(
            contains_labels=False,
            final=final,
            supports=prepared,
            frame_ids=frame_ids,
            timestamps=timestamps,
            target_uv=evidence["kp2d"][..., :2],
            target_confidence=evidence["kp2d"][..., 2],
            reliable_visible=torch.from_numpy(reliable),
            image_size=torch.tensor([frames.shape[2], frames.shape[1]])
            .expand(frame_count, 2)
            .clone(),
            fallback_reason=fallback,
        )
        with atomic_output(output) as stream:
            torch.save(episode, stream)
    finally:
        backend.close()
    return {"frames": frame_count, "supports": len(prepared), "fallback_reason": fallback}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument(
        "--input", required=True, help="RGB, calibration and permitted 2D tracker inputs (JSON)"
    )
    parser.add_argument("--output", required=True, help="Output episode.pt")
    parser.add_argument("--supports", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    print(
        json.dumps(
            prepare(load_config(args.config), args.input, args.output, args.supports, args.device)
        )
    )


if __name__ == "__main__":
    main()
