"""Extract camera-conditioned dense observations from physically masked RGB frames."""

from contextlib import contextmanager
from pathlib import Path
from typing import NamedTuple
import importlib
import os
import sys
import tempfile
import threading

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

_RUNTIME_LOCK = threading.RLock()


class ExtractedEvidence(NamedTuple):
    uv: torch.Tensor
    confidence: torch.Tensor
    features: torch.Tensor
    reliable_visible: torch.Tensor
    reliability_source: str


@contextmanager
def _upstream_cwd(root):
    previous = Path.cwd()
    os.chdir(root)
    try:
        yield
    finally:
        os.chdir(previous)


def _freeze(module):
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad_(False)
    return module


class FeatureOnlyPHMR(torch.nn.Module):
    """Register genuine PHMR networks without constructing unused body utilities.

    Upstream PHMREncoder.extract_features calls these four attributes; the fifth
    component (TwoWayTransformer) is registered inside the original SMPLDecoder.
    This container never computes mesh, joints, prompts, features or predictions.
    Those computations remain the original upstream module implementations.
    """

    def __init__(self, cfg, cam_encoder, image_encoder, prompt_encoder, smpl_decoder, train=True):
        super().__init__()
        self.cfg = cfg
        self.image_encoder = image_encoder
        self.cam_encoder = cam_encoder
        self.prompt_encoder = prompt_encoder
        self.smpl_decoder = smpl_decoder
        self.is_train = bool(train)


@contextmanager
def _feature_only_constructor(module):
    # Upstream builder resolves this one global symbol. Do not modify its source
    # or replace any algorithm. Serialize construction and restore on all exits.
    with _RUNTIME_LOCK:
        original = module.PHMR
        module.PHMR = FeatureOnlyPHMR
        try:
            yield
        finally:
            module.PHMR = original


def _box_iou(first, second):
    """Elementwise xyxy IoU; invalid detections contribute zero, never NaN."""
    valid = torch.isfinite(first).all(-1) & torch.isfinite(second).all(-1)
    valid &= (first[:, 2] > first[:, 0]) & (first[:, 3] > first[:, 1])
    valid &= (second[:, 2] > second[:, 0]) & (second[:, 3] > second[:, 1])
    first = torch.where(torch.isfinite(first), first, torch.zeros_like(first))
    second = torch.where(torch.isfinite(second), second, torch.zeros_like(second))
    lower = torch.maximum(first[:, :2], second[:, :2])
    upper = torch.minimum(first[:, 2:], second[:, 2:])
    intersection = (upper - lower).clamp_min(0).prod(-1)
    area_first = (first[:, 2:] - first[:, :2]).clamp_min(0).prod(-1)
    area_second = (second[:, 2:] - second[:, :2]).clamp_min(0).prod(-1)
    iou = intersection / (area_first + area_second - intersection).clamp_min(1e-8)
    return torch.where(valid, iou, torch.zeros_like(iou))


class RGBFrontend:
    """Load the official single-person tracking, 2D pose, and image feature models."""

    def __init__(self, paths, temp_root):
        self.root = Path(paths["upstream_root"]).resolve()
        data = self.root / "data"
        self.resources = {
            "yolo": Path(paths.get("rgb_yolo", data / "third_party/yolo/yolov8x.pt")),
            "vitpose": Path(paths.get("rgb_vitpose", data / "third_party/vitpose-h-multi-coco.pth")),
            "phmr_config": Path(paths.get("rgb_phmr_dir", data / "third_party/phmr")) / "config.yaml",
            "dense_config": Path(paths.get("rgb_dense_dir", data / "checkpoints/dense_kpt"))
            / "config.yaml",
        }
        for path in self.resources.values():
            if not path.is_file():
                raise FileNotFoundError(path)
        self.config = {
            "temp_root": temp_root,
            "ambiguous_frame_policy": "exclude",
            "geometry_consistency": True,
        }
        self.models = None

    def _load_models(self):
        if self.models is not None:
            return
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one CUDA GPU before real RGB extraction")
        loaded = sys.modules.get("src")
        if (
            loaded is not None
            and getattr(loaded, "__file__", None)
            and not Path(loaded.__file__).resolve().is_relative_to(self.root)
        ):
            raise RuntimeError(
                "Another external src package is loaded; use an isolated frontend process"
            )
        sys.path.insert(0, str(self.root))
        sys.path.insert(0, str(self.root / "third_party/PromptHMR"))
        from omegaconf import OmegaConf

        phmr_config = OmegaConf.load(self.resources["phmr_config"])
        if phmr_config.MODEL.BACKBONE != "dinov2_vitl14":
            raise ValueError(
                "Only the locally constructed released dinov2_vitl14 PHMR is supported; refusing torch.hub downloads"
            )
        yolo_settings = Path(self.config["temp_root"]).resolve() / "ultralytics"
        yolo_settings.mkdir(parents=True, exist_ok=True)
        os.environ["YOLO_CONFIG_DIR"] = str(yolo_settings)
        with _RUNTIME_LOCK, _upstream_cwd(self.root):
            tracker = importlib.import_module("src.processors.tracker").Tracker
            pose_cls = importlib.import_module("src.processors.vitpose").ViTPose
            dense_cls = importlib.import_module("src.models.dense2d").DKPModel
            phmr_module = importlib.import_module("src.processors.phmr")
            image_cls = phmr_module.PHMREncoder
            pose = _freeze(pose_cls(str(self.resources["vitpose"])).cuda())
            dense = dense_cls(str(self.resources["dense_config"].parent), device="cuda")
            _freeze(dense.model)
            with _feature_only_constructor(phmr_module):
                image = _freeze(image_cls(str(self.resources["phmr_config"].parent)))
        self.models = {"tracker_class": tracker, "pose": pose, "dense": dense, "image": image}

    def _boxes_from_masked_pixels(self, frames):
        # Tracker has persist=True internally. A new instance for every task
        # prevents a previous complete-video track from entering a masked task.
        directory = Path(self.config["temp_root"]).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="masked-track-", dir=directory) as temporary:
            path = Path(temporary) / "masked.avi"
            h, w = frames[0].shape[:2]
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 30.0, (w, h))
            if not writer.isOpened():
                raise RuntimeError(
                    "Lossless FFV1 writer unavailable; refusing lossy or original-video fallback"
                )
            try:
                for frame in frames:
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
            finally:
                writer.release()
            tracker = self.models["tracker_class"](str(self.resources["yolo"]))
            _freeze(tracker.yolo.model)
            original_track = tracker.yolo.track
            raw_boxes = torch.full((len(frames), 4), float("nan"))
            observed = torch.zeros(len(frames), dtype=torch.bool)

            def single_person_stream(*args, **kwargs):
                # Upstream Tracker selects the longest/largest track but does
                # not constrain YOLO classes. Restrict this owned instance to
                # people and refuse ambiguous identities instead of changing M's
                # target person. No original-video identity state is supplied.
                kwargs["classes"] = [0]
                for index, result in enumerate(original_track(*args, **kwargs)):
                    if index >= len(frames):
                        raise RuntimeError("Detector emitted more frames than the masked video")
                    detections = result.boxes
                    if detections is not None:
                        people = detections.cls.detach().cpu().long() == 0
                        count = int(people.sum())
                        if count > 1 and self.config.get("ambiguous_frame_policy", "fail") == "fail":
                            raise ValueError(
                                "Multiple visible people make identity ambiguous in the single-person RGB protocol"
                            )
                        # An ambiguous frame contributes no box, UV or feature.
                        # Never choose one of its people as trusted evidence.
                        if count == 1 and detections.id is not None:
                            raw_boxes[index] = detections.xyxy.detach().cpu()[people][0]
                            observed[index] = True
                    yield result

            tracker.yolo.track = single_person_stream
            boxes = tracker.track_main_person(str(path)).cpu().float()
        if boxes.shape != (len(frames), 4) or not bool(torch.isfinite(boxes).all()):
            raise RuntimeError("Tracker output has invalid frame correspondence")
        # Interpolated boxes may condition a proposal, but are not detections.
        # Do not turn their possible black/background hallucinations into O.
        observed &= _box_iou(boxes, raw_boxes) >= float(
            self.config.get("minimum_detection_box_iou", 0.5)
        )
        return boxes, observed

    def _pose_dense(self, frames, boxes):
        pose, dense = self.models["pose"], self.models["dense"]
        dataset = pose.get_inference_dataset(frames, boxes.numpy())
        keypoints = []
        loader = DataLoader(
            dataset,
            batch_size=int(self.config.get("vitpose_batch_size", 8)),
            shuffle=False,
            num_workers=0,
        )
        for images, centers, scales in loader:
            keypoints.append(pose.keypoints_from_heatmaps(pose(images.cuda()), centers, scales).cpu())
        keypoints = torch.cat(keypoints, dim=0)
        dataset = dense.get_inference_dataset(frames, boxes.numpy(), keypoints.numpy())
        loader = DataLoader(
            dataset, batch_size=int(self.config.get("dense_batch_size", 8)), shuffle=False, num_workers=0
        )
        dense_points = []
        for images, centers, scales, sparse in loader:
            dense_points.append(
                torch.from_numpy(dense.forward(images.cuda(), centers, scales, sparse.cuda()))
            )
        return keypoints.float(), torch.cat(dense_points, dim=0).float()

    @torch.no_grad()
    def __call__(self, masked_rgb, calibration):
        if (
            not isinstance(masked_rgb, torch.Tensor)
            or masked_rgb.dtype != torch.uint8
            or masked_rgb.ndim != 4
            or masked_rgb.shape[-1] != 3
        ):
            raise ValueError("RGB plugin requires uint8 [T,H,W,3] masked pixels")
        expected = {"K", "image_size", "frame_ids", "frame_valid", "allowed_mask"}
        if set(calibration) not in (expected, expected | {"seed"}):
            raise ValueError(
                "RGB plugin accepts only fixed calibration/frame metadata and the allowed mask"
            )
        t, h, w, _ = masked_rgb.shape
        if calibration["K"].shape != (t, 3, 3) or calibration["allowed_mask"].shape != (t, 595):
            raise ValueError("Camera or 595-point topology differs from RGB input")
        frames = [np.ascontiguousarray(frame) for frame in masked_rgb.cpu().numpy()]
        nonblack = torch.tensor([bool(frame.any()) for frame in frames])
        eligible = (
            nonblack & calibration["frame_valid"].cpu() & calibration["allowed_mask"].cpu().any(-1)
        )
        if not bool(eligible.any()):
            raise ValueError("No permitted real RGB frame is available for extraction")
        self._load_models()
        boxes, detected = self._boxes_from_masked_pixels(frames)
        box_valid = detected & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        if not bool((box_valid & eligible).any()):
            raise ValueError(
                "No permitted person was detected; dense correspondences cannot be fabricated"
            )
        # An invalid crop has no meaningful evidence. Exclude it before calling
        # upstream datasets, rather than inventing a full-image person box.
        indices = torch.nonzero(box_valid & eligible).flatten()
        selected = [frames[int(i)] for i in indices]
        selected_boxes = boxes[indices]
        sparse, dense_points = self._pose_dense(selected, selected_boxes)
        perturbed = [
            np.clip(
                frame.astype(np.float32) * float(self.config.get("brightness_factor", 0.9)), 0, 255
            ).astype(np.uint8)
            for frame in selected
        ]
        # Re-estimate boxes and keypoints in this second observation pass too.
        perturbed_boxes, second_detected = self._boxes_from_masked_pixels(perturbed)
        second_box_valid = (
            second_detected
            & (perturbed_boxes[:, 2] > perturbed_boxes[:, 0])
            & (perturbed_boxes[:, 3] > perturbed_boxes[:, 1])
        )
        consistency = torch.zeros((len(selected), 595), dtype=torch.bool)
        second_indices = torch.nonzero(second_box_valid).flatten()
        if len(second_indices):
            second_frames = [perturbed[int(i)] for i in second_indices]
            second_sparse, second_dense = self._pose_dense(
                second_frames, perturbed_boxes[second_indices]
            )
            distance = torch.linalg.vector_norm(
                dense_points[second_indices, :, :2] - second_dense[:, :, :2], dim=-1
            )
            consistency[second_indices] = torch.isfinite(distance) & (
                distance <= float(self.config.get("consistency_max_px", 20.0))
            )
            sparse_ok = (
                second_sparse[:, :, -1] >= float(self.config.get("min_sparse_confidence", 0.5))
            ).sum(-1) >= int(self.config.get("min_sparse_count", 7))
            consistency[second_indices] &= sparse_ok[:, None]
            consistency[second_indices] &= torch.isfinite(second_dense[:, :, -1]) & (
                second_dense[:, :, -1] > float(self.config.get("dense_threshold_raw", 10.0))
            )
        if self.config.get("geometry_consistency", False):
            shift = max(1, round(w * float(self.config.get("geometry_shift_fraction", 0.03))))
            translated = []
            for frame in selected:
                moved = np.zeros_like(frame)
                moved[:, shift:] = frame[:, :-shift]
                translated.append(moved)
            moved_boxes, moved_detected = self._boxes_from_masked_pixels(translated)
            good = (
                moved_detected
                & (moved_boxes[:, 2] > moved_boxes[:, 0])
                & (moved_boxes[:, 3] > moved_boxes[:, 1])
            )
            selected_moved = torch.nonzero(good).flatten()
            equivariant = torch.zeros_like(consistency)
            if len(selected_moved):
                moved_sparse, moved_dense = self._pose_dense(
                    [translated[int(i)] for i in selected_moved], moved_boxes[selected_moved]
                )
                moved_uv = moved_dense[:, :, :2] - torch.tensor([shift, 0.0])
                distance = torch.linalg.vector_norm(
                    moved_uv - dense_points[selected_moved, :, :2], dim=-1
                )
                diagonal = torch.linalg.vector_norm(
                    selected_boxes[selected_moved, 2:] - selected_boxes[selected_moved, :2], dim=-1
                )
                threshold = (
                    diagonal * float(self.config.get("geometry_consistency_max_fraction", 0.015))
                ).clamp_min(2.0)
                sparse_ok = (
                    moved_sparse[:, :, -1] >= float(self.config.get("min_sparse_confidence", 0.5))
                ).sum(-1) >= int(self.config.get("min_sparse_count", 7))
                equivariant[selected_moved] = (
                    torch.isfinite(distance) & (distance <= threshold[:, None]) & sparse_ok[:, None]
                )
                equivariant[selected_moved] &= moved_dense[:, :, -1] > float(
                    self.config.get("dense_threshold_raw", 10.0)
                )
                equivariant[selected_moved] &= dense_points[selected_moved, :, 0] < w - shift
            consistency &= equivariant
        image = self.models["image"]
        dataset = image.get_inference_dataset(selected, selected_boxes, calibration["K"][indices].cpu())
        loader = DataLoader(
            dataset,
            batch_size=int(self.config.get("feature_batch_size", 4)),
            shuffle=False,
            num_workers=0,
            collate_fn=lambda items: items,
        )
        features = []
        for batch in loader:
            with torch.amp.autocast("cuda"):
                features.append(image(batch).float().cpu())
        features = torch.cat(features).reshape(len(indices), -1)
        if dense_points.shape != (len(indices), 595, 3) or features.shape[1] % 1024:
            raise RuntimeError("Upstream dense topology or PHMR token layout changed")
        if not bool(torch.isfinite(dense_points).all()) or not bool(torch.isfinite(features).all()):
            raise FloatingPointError("Nonfinite upstream RGB evidence")
        raw = dense_points[:, :, -1]
        if bool((raw < 0).any()):
            raise ValueError("Dense inverse-variance score cannot be negative")
        confidence = raw / (raw + float(self.config.get("confidence_scale", 100.0)))
        confidence = confidence.clamp_max(1 - torch.finfo(confidence.dtype).eps)
        uv = dense_points[:, :, :2]
        inside = (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
        sparse_good = (sparse[:, :, -1] >= float(self.config.get("min_sparse_confidence", 0.5))).sum(
            -1
        ) >= int(self.config.get("min_sparse_count", 7))
        reliable = (
            inside
            & consistency
            & sparse_good[:, None]
            & (raw > float(self.config.get("dense_threshold_raw", 10.0)))
        )
        result_uv = torch.zeros((t, 595, 2), dtype=torch.float32)
        result_confidence = torch.zeros((t, 595), dtype=torch.float32)
        result_reliable = torch.zeros((t, 595), dtype=torch.bool)
        result_features = torch.zeros((t, features.shape[-1]), dtype=torch.float32)
        result_uv[indices], result_confidence[indices] = uv, confidence
        result_reliable[indices], result_features[indices] = reliable, features
        return ExtractedEvidence(
            result_uv,
            result_confidence,
            result_features,
            result_reliable,
            "dense_inverse_variance_plus_vitpose_photometric"
            + ("_translation" if self.config.get("geometry_consistency", False) else ""),
        )
