"""Project-owned orchestration of frozen upstream RGB components.

Only masked pixels enter the component plugin. Camera calibration must be an
independently supplied NPZ. Algorithms, networks and weights remain upstream.
"""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import argparse
import hashlib
import importlib
import importlib.util
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import tempfile
import threading

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from motionttt.contracts import ObservationBundle
from motionttt.observations.extraction import ExtractedEvidence, FixedImageRectangle, MaskedRGBExtractor

PINNED_UPSTREAM = "cfc1cdc44368228438ff579158f19e135173fa42"
PACKAGES = ("torch", "torchvision", "ultralytics", "lap", "timm", "decord", "omegaconf",
            "pandas", "einops", "smplx", "yacs", "pytorch_lightning", "xformers",
            "open_clip", "pycocotools", "scipy", "joblib", "cv2", "skimage", "av")
DIAGNOSTIC_CAMERA_SOURCE = "fixed_uncalibrated_image_metadata_assumption"
PHMR_MODES = ("feature_only", "full")
UNUSED_BODY_RESOURCES = frozenset({"smplx_neutral", "smpl_neutral", "smplx_to_smpl", "smplx_to_smpl_joints"})
_RUNTIME_LOCK = threading.RLock()
COMPONENT_FILES = ("src/processors/tracker.py", "src/processors/vitpose/vitpose.py",
                   "src/processors/phmr.py", "src/models/dense2d/__init__.py",
                   "third_party/PromptHMR/prompt_hmr/models/phmr.py")


class RGBPreflightError(RuntimeError):
    def __init__(self, report):
        self.report = report
        super().__init__("Frozen RGB frontend unavailable: " + json.dumps(report["missing"], ensure_ascii=False))


def _sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _resources(config):
    root = Path(config["upstream_root"]).resolve()
    directory = root / "data"
    checkpoints = directory / "checkpoints/dense_kpt/checkpoints"
    candidates = sorted(p for p in checkpoints.glob("*.ckpt") if not p.name.startswith("._"))
    values = {
        "yolo": directory / "third_party/yolo/yolov8x.pt",
        "vitpose": directory / "third_party/vitpose-h-multi-coco.pth",
        "phmr_config": directory / "third_party/phmr/config.yaml",
        "phmr_checkpoint": directory / "third_party/phmr/checkpoint.ckpt",
        "dense_config": directory / "checkpoints/dense_kpt/config.yaml",
        "dense_checkpoint": candidates[-1] if candidates else checkpoints / "MISSING.ckpt",
        "smplx_neutral": directory / "body_models/smplx/SMPLX_NEUTRAL.npz",
        "smpl_neutral": directory / "body_models/smpl/SMPL_NEUTRAL.pkl",
        "smplx_to_smpl": directory / "body_models/smplx2smpl.pkl",
        "smplx_to_smpl_joints": directory / "body_models/smplx2smpl_joints.npy",
        "joint_regressor": root / "src/assets/lod6_to_joints.pt",
    }
    overrides = config.get("resources", {})
    if set(overrides) - set(values):
        raise ValueError("Unknown RGB resources: " + str(sorted(set(overrides) - set(values))))
    for name, path in overrides.items():
        resolved = Path(path).resolve()
        values[name] = resolved
    return {name: Path(path).resolve() for name, path in values.items()}


def preflight(config, *, require_camera=True):
    root = Path(config["upstream_root"]).resolve()
    resources = _resources(config)
    missing = []
    mode = config.get("phmr_mode", "feature_only")
    if mode not in PHMR_MODES:
        raise ValueError("phmr_mode must be feature_only or full")
    files = {}
    if mode == "full":
        canonical = _resources({"upstream_root": str(root), "phmr_mode": "full"})
        for name in UNUSED_BODY_RESOURCES:
            if resources[name] != canonical[name]:
                missing.append({"kind": "resource_layout", "name": name,
                                "reason": "Full upstream constructor requires its canonical body resource path",
                                "declared": str(resources[name]), "required": str(canonical[name])})
    for name, path in resources.items():
        available = path.is_file() and path.stat().st_size > 0
        required = mode == "full" or name not in UNUSED_BODY_RESOURCES
        files[name] = {"path": str(path), "available": available, "required": required, "bytes": path.stat().st_size if available else None}
        if not available and required:
            missing.append({"kind": "resource", "name": name, "path": str(path)})
    for relative in COMPONENT_FILES:
        if not (root / relative).is_file():
            missing.append({"kind": "source", "path": str(root / relative)})
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = importlib.util.find_spec(package) is not None
        except (ImportError, ValueError):
            packages[package] = False
        if not packages[package]:
            missing.append({"kind": "python_package", "name": package})
    revision = None
    try:
        revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        changed = subprocess.check_output(["git", "-C", str(root), "diff", "HEAD", "--", "src", "third_party/PromptHMR"], text=True)
        if changed.strip():
            missing.append({"kind": "source_integrity", "reason": "Unrecorded upstream source edits"})
    except (subprocess.CalledProcessError, FileNotFoundError):
        missing.append({"kind": "source_revision", "reason": "Cannot verify upstream Git revision"})
    if revision is not None and revision != config.get("expected_commit", PINNED_UPSTREAM):
        missing.append({"kind": "source_revision", "actual": revision, "expected": config.get("expected_commit", PINNED_UPSTREAM)})
    if resources["phmr_config"].parent != resources["phmr_checkpoint"].parent:
        missing.append({"kind": "resource_layout", "reason": "PHMR config and checkpoint must share their model folder"})
    selected_dense = sorted(resources["dense_config"].parent.joinpath("checkpoints").glob("*.ckpt"))
    if selected_dense and selected_dense[-1].resolve() != resources["dense_checkpoint"]:
        missing.append({"kind": "resource_layout", "reason": "Declared dense checkpoint differs from upstream's latest-file selection"})
    if require_camera:
        camera = config.get("camera_file")
        source = config.get("camera_source")
        if not camera or not Path(camera).is_file():
            missing.append({"kind": "camera", "reason": "Independent camera NPZ is required", "path": camera})
        elif Path(camera).is_file():
            try:
                with np.load(camera, allow_pickle=False) as calibration:
                    required = {"K", "T_camera_from_world", "image_size", "frame_ids", "timestamps"}
                    if not required.issubset(calibration.files):
                        raise ValueError("Camera schema requires K, T_camera_from_world, image_size, frame_ids, timestamps")
                    length = len(calibration["frame_ids"])
                    shapes = {"K": (length, 3, 3), "T_camera_from_world": (length, 4, 4),
                              "image_size": (length, 2), "frame_ids": (length,), "timestamps": (length,)}
                    if length < 1 or any(calibration[key].shape != shape for key, shape in shapes.items()):
                        raise ValueError("Camera arrays have inconsistent shapes")
                    if any(not np.isfinite(calibration[key]).all() for key in required):
                        raise ValueError("Camera arrays must be finite")
                    if not np.all(np.diff(calibration["timestamps"]) > 0):
                        raise ValueError("Camera times must strictly increase")
                    if not np.allclose(calibration["T_camera_from_world"][:, 3], [0, 0, 0, 1], atol=1e-5):
                        raise ValueError("Camera transforms must be homogeneous")
                    if source == DIAGNOSTIC_CAMERA_SOURCE:
                        width, height = calibration["image_size"].T
                        assumed = np.zeros((length, 3, 3), dtype=np.float32)
                        assumed[:, 0, 0] = assumed[:, 1, 1] = np.maximum(width, height)
                        assumed[:, 0, 2] = width / 2
                        assumed[:, 1, 2] = height / 2
                        assumed[:, 2, 2] = 1
                        if not np.allclose(calibration["K"], assumed) or not np.allclose(calibration["T_camera_from_world"], np.eye(4)[None]):
                            raise ValueError("Diagnostic camera must be exactly the declared fixed image-size assumption")
            except (OSError, ValueError, KeyError) as error:
                missing.append({"kind": "camera_schema", "reason": str(error)})
        independent = source in ("sensor_calibration", "background_slam", "benchmark_known_camera", "independent_calibration")
        diagnostic = source == DIAGNOSTIC_CAMERA_SOURCE and config.get("allow_diagnostic_camera") is True
        if not independent and not diagnostic:
            missing.append({"kind": "camera_provenance", "reason": "Declare an independent camera source; human GT-derived cameras are unsupported"})
    return {"schema_version": 2, "phmr_mode": mode, "ready": not missing, "missing": missing, "resources": files,
            "packages": packages, "upstream_root": str(root), "upstream_commit": revision,
            "device_required": "cuda, exactly one visible GPU", "gpu_allocated": False,
            "network_downloads_performed": False, "real_rgb_extraction_verified": False,
            "camera_estimation_from_human": False, "natural_visibility_verified": False,
            "diagnostic_only": config.get("camera_source") == DIAGNOSTIC_CAMERA_SOURCE}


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


def _assert_checkpoint_parameters(module, path, *, key_transform=None, ignored_prefixes=(), ignored_exact=()):
    # Verify every actually registered network parameter and persistent buffer,
    # not just the permissive upstream loader return value. An unexpected vision
    # key is never silently discarded by the feature-only integration.
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state, dict):
        raise RuntimeError("Checkpoint must contain a tensor state dictionary")
    state = {(key_transform(k) if key_transform else k): v for k, v in state.items()}
    expected = module.state_dict()
    missing = sorted(set(expected) - set(state))
    ignored = sorted(k for k in set(state) - set(expected)
                     if k in ignored_exact or any(k.startswith(prefix) for prefix in ignored_prefixes))
    unexpected = sorted(set(state) - set(expected) - set(ignored))
    bad_shape, nonfinite = [], []
    for key in set(expected) & set(state):
        value = state[key]
        if not isinstance(value, torch.Tensor) or value.shape != expected[key].shape:
            bad_shape.append(key)
        elif (value.is_floating_point() or value.is_complex()) and not bool(torch.isfinite(value).all()):
            nonfinite.append(key)
    if missing or unexpected or bad_shape or nonfinite:
        raise RuntimeError("Released checkpoint failed strict network verification: " + json.dumps({
            "missing": missing[:30], "unexpected": unexpected[:30],
            "shape": bad_shape[:30], "nonfinite": nonfinite[:30]}))
    report = {"path": str(path), "sha256": _sha(path), "verified_network_state_keys": len(expected),
              "verified_parameter_keys": len(dict(module.named_parameters())),
              "ignored_unused_keys": ignored,
              "ignored_unused_body_keys": [k for k in ignored if k.startswith(("smplx.", "smpl.")) or k == "smplx2smpl"],
              "ignored_unused_clip_keys": [k for k in ignored if k.startswith("prompt_encoder.clip_encoder.")],
              "ignored_counts_by_prefix": {prefix: sum(k.startswith(prefix) for k in ignored) for prefix in ignored_prefixes},
              "ignored_prefixes": list(ignored_prefixes),
              "ignored_exact": list(ignored_exact), "shape_and_finite_verified": True}
    del checkpoint, state
    return report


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


class UpstreamRGBPlugin:
    """No original paths, boxes, motion or test targets are stored in this object."""
    def __init__(self, config):
        self.config = dict(config)
        self.root = Path(config["upstream_root"]).resolve()
        self.resources = _resources(config)
        report = preflight(config, require_camera=False)
        if not report["ready"]:
            raise RGBPreflightError(report)
        self.models = None
        self._configuration_provenance = None
        self._resource_identity = None
        if config.get("person_protocol", "single_person_only") != "single_person_only":
            raise ValueError("The current RGB frontend requires an explicitly single-person clip; multi-person identity anchoring is not implemented")
        if config.get("ambiguous_frame_policy", "fail") not in ("fail", "exclude"):
            raise ValueError("Unknown ambiguous-frame policy")
        detector_iou = float(config.get("minimum_detection_box_iou", .5))
        if not math.isfinite(detector_iou) or not 0 < detector_iou <= 1:
            raise ValueError("minimum_detection_box_iou must lie in (0,1]")
        for field, default in (("confidence_scale", 100.), ("consistency_max_px", 20.),
                               ("brightness_factor", .9), ("dense_threshold_raw", 10.)):
            value = float(config.get(field, default))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(field + " must be finite and positive")
        for name, default in (("geometry_shift_fraction", .03), ("geometry_consistency_max_fraction", .015)):
            value = float(config.get(name, default))
            if not math.isfinite(value) or not 0 < value < 1:
                raise ValueError(name + " must lie in (0,1)")
        if config.get("device", "cuda") != "cuda":
            raise ValueError("Released PHMR implementation explicitly requires CUDA")

    def configuration_fingerprint(self):
        """Closed numerical provenance, without camera data, paths or credentials.

        Hash frozen resource bytes once, then guard their file identity on each
        use. The actual options remain explicit so a selector/quality threshold
        change cannot accidentally reuse another task bank. Cache locations do
        not participate in the computation identity.
        """
        if self._configuration_provenance is None:
            used = {name: path for name, path in self.resources.items()
                    if self.config.get("phmr_mode", "feature_only") == "full" or name not in UNUSED_BODY_RESOURCES}
            self._resource_identity = {
                name: (path.stat().st_dev, path.stat().st_ino, path.stat().st_size, path.stat().st_mtime_ns)
                for name, path in used.items()}
            resource_bytes = {name: {"sha256": _sha(path), "bytes": path.stat().st_size}
                              for name, path in used.items()}
            tracked = subprocess.check_output(["git", "-C", str(self.root), "ls-files", "-z", "--",
                                               "src", "third_party/PromptHMR"]).decode().split("\0")
            source_files = {relative: _sha(self.root / relative)
                            for relative in sorted(tracked)
                            if relative and (self.root / relative).is_file() and
                            Path(relative).suffix in (".py", ".yaml", ".yml", ".json")}
            # PromptHMR is a Git submodule: the parent ls-files records only its
            # gitlink. Hash actual child source/config bytes and its own commit.
            prompt_root = self.root / "third_party/PromptHMR"
            for child in sorted(prompt_root.rglob("*")):
                if child.is_file() and child.suffix in (".py", ".yaml", ".yml", ".json"):
                    source_files[str(child.relative_to(self.root))] = _sha(child)
            prompt_commit = subprocess.check_output(["git", "-C", str(prompt_root), "rev-parse", "HEAD"], text=True).strip()
            package_names = {"pytorch_lightning": "pytorch-lightning", "open_clip": "open-clip-torch",
                             "cv2": "opencv-python", "skimage": "scikit-image"}
            versions = {name: importlib.metadata.version(package_names.get(name, name)) for name in PACKAGES}
            yolo_module = importlib.util.find_spec("ultralytics")
            yolo_root = Path(yolo_module.origin).parent
            yolo_defaults = {relative: _sha(yolo_root / relative)
                             for relative in ("cfg/default.yaml", "cfg/trackers/botsort.yaml", "cfg/trackers/bytetrack.yaml")}
            self._configuration_provenance = {
                "schema_version": 1, "adapter_kind": "project_owned_frozen_upstream_rgb",
                "adapter_source_sha256": _sha(__file__),
                "upstream_commit": subprocess.check_output(["git", "-C", str(self.root), "rev-parse", "HEAD"], text=True).strip(),
                "prompt_hmr_commit": prompt_commit,
                "upstream_tracked_source_sha256": hashlib.sha256(json.dumps(source_files,sort_keys=True).encode()).hexdigest(),
                "upstream_source_files": source_files,
                "resources": resource_bytes, "package_versions": versions,
                "yolo_default_config_sha256": yolo_defaults,
                "model_protocol": {"phmr_backbone": "dinov2_vitl14", "clip_encoder": None,
                    "text_prompt": False, "phmr_input_size": 896, "feature_tokens": [2,1024],
                    "dense_topology": 595, "vitpose_topology": 17, "confidence_codec": "raw/(raw+scale)",
                    "temporary_video": "FFV1 RGB-to-BGR lossless, ordered carrier at 30fps",
                    "tracker_reset_per_task": True, "yolo_classes": [0], "yolo_detection_conf": .5,
                    "interpolated_boxes_are_observations": False,
                    "observed_requires_detection_track_id": True,
                    "autocast": "torch.amp.autocast(cuda) default float16"}}
        for name, identity in self._resource_identity.items():
            path = self.resources[name]
            current = (path.stat().st_dev, path.stat().st_ino, path.stat().st_size, path.stat().st_mtime_ns)
            if current != identity:
                raise RuntimeError("Frozen RGB resource changed after fingerprinting; construct a new plugin: " + name)
        defaults = {"phmr_mode": "feature_only", "person_protocol": "single_person_only",
                    "minimum_detection_box_iou": .5, "confidence_scale": 100., "consistency_max_px": 20.,
                    "brightness_factor": .9, "dense_threshold_raw": 10., "min_sparse_confidence": .5,
                    "min_sparse_count": 7, "vitpose_batch_size": 8, "dense_batch_size": 8,
                    "feature_batch_size": 4, "device": "cuda",
                    "ambiguous_frame_policy": "fail", "geometry_consistency": False, "geometry_shift_fraction": .03,
                    "geometry_consistency_max_fraction": .015}
        options = {name: self.config.get(name, default) for name, default in defaults.items()}
        numerical = {"float32_matmul_precision": torch.get_float32_matmul_precision(),
                     "cuda_matmul_allow_tf32": torch.backends.cuda.matmul.allow_tf32,
                     "cudnn_allow_tf32": torch.backends.cudnn.allow_tf32,
                     "cudnn_deterministic": torch.backends.cudnn.deterministic,
                     "cudnn_benchmark": torch.backends.cudnn.benchmark,
                     "deterministic_algorithms": torch.are_deterministic_algorithms_enabled()}
        return json.loads(json.dumps({**self._configuration_provenance,
                                      "output_options": options, "numerical_policy": numerical},sort_keys=True,allow_nan=False))

    def fingerprint(self):
        return self.configuration_fingerprint()

    def _load_models(self):
        if self.models is not None:
            return
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one CUDA GPU before real RGB extraction")
        loaded = sys.modules.get("src")
        if loaded is not None and getattr(loaded, "__file__", None) and not Path(loaded.__file__).resolve().is_relative_to(self.root):
            raise RuntimeError("Another external src package is loaded; use an isolated frontend process")
        sys.path.insert(0, str(self.root))
        sys.path.insert(0, str(self.root / "third_party/PromptHMR"))
        from omegaconf import OmegaConf
        phmr_config = OmegaConf.load(self.resources["phmr_config"])
        if phmr_config.MODEL.BACKBONE != "dinov2_vitl14":
            raise ValueError("Only the locally constructed released dinov2_vitl14 PHMR is supported; refusing torch.hub downloads")
        yolo_settings = Path(self.config["temp_root"]).resolve().parent / "ultralytics"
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
            if self.config.get("phmr_mode", "feature_only") == "feature_only":
                with _feature_only_constructor(phmr_module):
                    image = _freeze(image_cls(str(self.resources["phmr_config"].parent)))
                body_prefixes, body_exact = ("smplx.", "smpl.", "prompt_encoder.clip_encoder."), ("smplx2smpl",)
            else:
                image = _freeze(image_cls(str(self.resources["phmr_config"].parent)))
                body_prefixes, body_exact = ("prompt_encoder.clip_encoder.",), ()
            self.weight_verification = {
                "vitpose": _assert_checkpoint_parameters(pose, self.resources["vitpose"], key_transform=lambda k: k.replace("keypoint_head.", "")),
                "dense": _assert_checkpoint_parameters(dense.model, self.resources["dense_checkpoint"]),
                "phmr": _assert_checkpoint_parameters(image.phmr, self.resources["phmr_checkpoint"], ignored_prefixes=body_prefixes, ignored_exact=body_exact)}
            self.weight_verification["phmr"]["unused_reason"] = {
                "body": "PHMREncoder.extract_features never calls SMPL/SMPLX or body conversion utilities",
                "clip": "Original upstream _build_custom_phmr fixes clip_encoder=None; this adapter supplies no text prompt"}
        self.models = {"tracker_class": tracker, "pose": pose, "dense": dense, "image": image}

    def _boxes_from_masked_pixels(self, frames):
        # Tracker has persist=True internally. A new instance for every task
        # prevents a previous complete-video track from entering a masked task.
        directory = Path(self.config["temp_root"]).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="masked-track-", dir=directory) as temporary:
            path = Path(temporary) / "masked.avi"
            h, w = frames[0].shape[:2]
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 30., (w, h))
            if not writer.isOpened():
                raise RuntimeError("Lossless FFV1 writer unavailable; refusing lossy or original-video fallback")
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
                            raise ValueError("Multiple visible people make identity ambiguous in the single-person RGB protocol")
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
        observed &= _box_iou(boxes, raw_boxes) >= float(self.config.get("minimum_detection_box_iou", .5))
        return boxes, observed

    def _pose_dense(self, frames, boxes):
        pose, dense = self.models["pose"], self.models["dense"]
        dataset = pose.get_inference_dataset(frames, boxes.numpy())
        keypoints = []
        loader = DataLoader(dataset, batch_size=int(self.config.get("vitpose_batch_size", 8)), shuffle=False, num_workers=0)
        for images, centers, scales in loader:
            keypoints.append(pose.keypoints_from_heatmaps(pose(images.cuda()), centers, scales).cpu())
        keypoints = torch.cat(keypoints, dim=0)
        dataset = dense.get_inference_dataset(frames, boxes.numpy(), keypoints.numpy())
        loader = DataLoader(dataset, batch_size=int(self.config.get("dense_batch_size", 8)), shuffle=False, num_workers=0)
        dense_points = []
        for images, centers, scales, sparse in loader:
            dense_points.append(torch.from_numpy(dense.forward(images.cuda(), centers, scales, sparse.cuda())))
        return keypoints.float(), torch.cat(dense_points, dim=0).float()

    @torch.no_grad()
    def __call__(self, masked_rgb, calibration):
        if not isinstance(masked_rgb, torch.Tensor) or masked_rgb.dtype != torch.uint8 or masked_rgb.ndim != 4 or masked_rgb.shape[-1] != 3:
            raise ValueError("RGB plugin requires uint8 [T,H,W,3] masked pixels")
        expected = {"K", "image_size", "frame_ids", "frame_valid", "allowed_mask"}
        if set(calibration) not in (expected, expected | {"seed"}):
            raise ValueError("RGB plugin accepts only fixed calibration/frame metadata and the allowed mask")
        t, h, w, _ = masked_rgb.shape
        if calibration["K"].shape != (t, 3, 3) or calibration["allowed_mask"].shape != (t, 595):
            raise ValueError("Camera or 595-point topology differs from RGB input")
        frames = [np.ascontiguousarray(frame) for frame in masked_rgb.cpu().numpy()]
        nonblack = torch.tensor([bool(frame.any()) for frame in frames])
        eligible = nonblack & calibration["frame_valid"].cpu() & calibration["allowed_mask"].cpu().any(-1)
        if not bool(eligible.any()):
            raise ValueError("No permitted real RGB frame is available for extraction")
        self._load_models()
        boxes, detected = self._boxes_from_masked_pixels(frames)
        box_valid = detected & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
        if not bool((box_valid & eligible).any()):
            raise ValueError("No permitted person was detected; dense correspondences cannot be fabricated")
        # An invalid crop has no meaningful evidence. Exclude it before calling
        # upstream datasets, rather than inventing a full-image person box.
        indices = torch.nonzero(box_valid & eligible).flatten()
        selected = [frames[int(i)] for i in indices]
        selected_boxes = boxes[indices]
        sparse, dense_points = self._pose_dense(selected, selected_boxes)
        perturbed = [np.clip(frame.astype(np.float32) * float(self.config.get("brightness_factor", .9)), 0, 255).astype(np.uint8) for frame in selected]
        # Re-estimate boxes and keypoints in this second observation pass too.
        perturbed_boxes, second_detected = self._boxes_from_masked_pixels(perturbed)
        second_box_valid = second_detected & (perturbed_boxes[:, 2] > perturbed_boxes[:, 0]) & (perturbed_boxes[:, 3] > perturbed_boxes[:, 1])
        consistency = torch.zeros((len(selected), 595), dtype=torch.bool)
        second_indices = torch.nonzero(second_box_valid).flatten()
        if len(second_indices):
            second_frames = [perturbed[int(i)] for i in second_indices]
            second_sparse, second_dense = self._pose_dense(second_frames, perturbed_boxes[second_indices])
            distance = torch.linalg.vector_norm(dense_points[second_indices, :, :2] - second_dense[:, :, :2], dim=-1)
            consistency[second_indices] = torch.isfinite(distance) & (distance <= float(self.config.get("consistency_max_px", 20.)))
            sparse_ok = (second_sparse[:, :, -1] >= float(self.config.get("min_sparse_confidence", .5))).sum(-1) >= int(self.config.get("min_sparse_count", 7))
            consistency[second_indices] &= sparse_ok[:, None]
            consistency[second_indices] &= torch.isfinite(second_dense[:, :, -1]) & (second_dense[:, :, -1] > float(self.config.get("dense_threshold_raw", 10.)))
        if self.config.get("geometry_consistency", False):
            shift = max(1, round(w * float(self.config.get("geometry_shift_fraction", .03))))
            translated = []
            for frame in selected:
                moved = np.zeros_like(frame); moved[:, shift:] = frame[:, :-shift]
                translated.append(moved)
            moved_boxes, moved_detected = self._boxes_from_masked_pixels(translated)
            good = moved_detected & (moved_boxes[:, 2] > moved_boxes[:, 0]) & (moved_boxes[:, 3] > moved_boxes[:, 1])
            selected_moved = torch.nonzero(good).flatten()
            equivariant = torch.zeros_like(consistency)
            if len(selected_moved):
                moved_sparse, moved_dense = self._pose_dense([translated[int(i)] for i in selected_moved], moved_boxes[selected_moved])
                moved_uv = moved_dense[:, :, :2] - torch.tensor([shift, 0.])
                distance = torch.linalg.vector_norm(moved_uv - dense_points[selected_moved, :, :2], dim=-1)
                diagonal = torch.linalg.vector_norm(selected_boxes[selected_moved, 2:] - selected_boxes[selected_moved, :2], dim=-1)
                threshold = (diagonal * float(self.config.get("geometry_consistency_max_fraction", .015))).clamp_min(2.)
                sparse_ok = (moved_sparse[:, :, -1] >= float(self.config.get("min_sparse_confidence", .5))).sum(-1) >= int(self.config.get("min_sparse_count", 7))
                equivariant[selected_moved] = torch.isfinite(distance) & (distance <= threshold[:, None]) & sparse_ok[:, None]
                equivariant[selected_moved] &= moved_dense[:, :, -1] > float(self.config.get("dense_threshold_raw", 10.))
                equivariant[selected_moved] &= (dense_points[selected_moved, :, 0] < w - shift)
            consistency &= equivariant
        image = self.models["image"]
        dataset = image.get_inference_dataset(selected, selected_boxes, calibration["K"][indices].cpu())
        loader = DataLoader(dataset, batch_size=int(self.config.get("feature_batch_size", 4)), shuffle=False, num_workers=0, collate_fn=lambda items: items)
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
        confidence = raw / (raw + float(self.config.get("confidence_scale", 100.)))
        confidence = confidence.clamp_max(1 - torch.finfo(confidence.dtype).eps)
        uv = dense_points[:, :, :2]
        inside = (uv[..., 0] >= 0) & (uv[..., 0] < w) & (uv[..., 1] >= 0) & (uv[..., 1] < h)
        sparse_good = (sparse[:, :, -1] >= float(self.config.get("min_sparse_confidence", .5))).sum(-1) >= int(self.config.get("min_sparse_count", 7))
        reliable = inside & consistency & sparse_good[:, None] & (raw > float(self.config.get("dense_threshold_raw", 10.)))
        result_uv = torch.zeros((t, 595, 2), dtype=torch.float32)
        result_confidence = torch.zeros((t, 595), dtype=torch.float32)
        result_reliable = torch.zeros((t, 595), dtype=torch.bool)
        result_features = torch.zeros((t, features.shape[-1]), dtype=torch.float32)
        result_uv[indices], result_confidence[indices] = uv, confidence
        result_reliable[indices], result_features[indices] = reliable, features
        return ExtractedEvidence(result_uv, result_confidence, result_features, result_reliable,
            "dense_inverse_variance_plus_vitpose_photometric" + ("_translation" if self.config.get("geometry_consistency", False) else "") + "_diagnostic")


def masked_plugin_factory(*, resources=None, **config):
    if resources:
        config["resources"] = resources
    return UpstreamRGBPlugin(config)


class ExternalRGBFrontend:
    def __init__(self, config):
        self.config = dict(config)
        report = preflight(config, require_camera=True)
        if not report["ready"]:
            raise RGBPreflightError(report)
        if not config.get("frame_root") or not config.get("temp_root"):
            raise ValueError("Declare classified frame_root in datasets and temp_root in assets")
        project_root = Path(__file__).resolve().parents[2]
        dataset_root = Path(config.get("dataset_root", project_root.parent / "datasets" / "MotionTTT")).resolve()
        assets_root = Path(config.get("assets_root", project_root / "assets")).resolve()
        if not Path(config["frame_root"]).resolve().is_relative_to(dataset_root):
            raise ValueError("Decoded RGB frames must be classified under the declared datasets root")
        if not Path(config["temp_root"]).resolve().is_relative_to(assets_root):
            raise ValueError("Extractor temporary/cache files must be classified under the assets root")
        maximum = config.get("maximum_frames")
        if maximum is not None and (not isinstance(maximum, int) or isinstance(maximum, bool) or maximum < 1):
            raise ValueError("maximum_frames must be a positive integer")
        self.plugin = UpstreamRGBPlugin(config)
        resources = {name: str(path) for name, path in self.plugin.resources.items()
                     if config.get("phmr_mode", "feature_only") == "full" or name not in UNUSED_BODY_RESOURCES}
        version = "external-rgb-v2"
        rectangles = [FixedImageRectangle(**row) for row in config.get("rectangles", [])]
        self.masked_extractor = MaskedRGBExtractor(self.plugin, version=version, resources=resources,
                                                  rectangles=rectangles, conservative_full_frame=True)

    def extract_video(self, video):
        import av
        source = Path(video).resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        source_hash = _sha(source)
        directory = Path(self.config["frame_root"]).resolve() / source_hash[:16]
        directory.mkdir(parents=True, exist_ok=True)
        frames, times, paths = [], [], []
        with av.open(str(source)) as container:
            stream = container.streams.video[0]
            for index, frame in enumerate(container.decode(stream)):
                if self.config.get("maximum_frames") is not None and index >= self.config["maximum_frames"]:
                    break
                if frame.pts is None or frame.time_base is None:
                    raise ValueError("Real decoded PTS is required; unknown FPS is not replaced by a guessed clock")
                rgb = frame.to_ndarray(format="rgb24")
                if frames and rgb.shape != frames[0].shape:
                    raise ValueError("Variable-resolution video needs explicit calibrated resampling")
                destination = directory / f"{index:06d}.png"
                if not cv2.imwrite(str(destination), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)):
                    raise IOError("Cannot write decoded RGB frame")
                paths.append(str(destination)); frames.append(rgb); times.append(float(frame.pts * frame.time_base))
        if not frames or not np.all(np.diff(times) > 0):
            raise ValueError("Decoded video timestamps must be nonempty and strictly increasing")
        t = len(frames); h, w = frames[0].shape[:2]
        with np.load(self.config["camera_file"], allow_pickle=False) as camera:
            required = {"K", "T_camera_from_world", "image_size", "frame_ids", "timestamps"}
            if not required.issubset(camera.files):
                raise ValueError("Camera NPZ requires K/T_camera_from_world/image_size/frame_ids/timestamps")
            arrays = {key: camera[key].copy() for key in required}
        if arrays["K"].shape != (t, 3, 3) or arrays["T_camera_from_world"].shape != (t, 4, 4):
            raise ValueError("Camera and decoded frame counts disagree")
        if not np.array_equal(arrays["frame_ids"], np.arange(t)) or arrays["image_size"].shape != (t, 2) or not np.all(arrays["image_size"] == [w, h]):
            raise ValueError("Independent camera metadata differs from decoded video")
        if arrays["timestamps"].shape != (t,) or not np.allclose(arrays["timestamps"], times, atol=1e-4, rtol=0):
            raise ValueError("Independent camera timestamps differ from actual decoded PTS")
        transform = torch.from_numpy(arrays["T_camera_from_world"]).float()
        # Explicitly re-express independent cameras in the first-camera frame.
        transform = transform @ torch.linalg.inv(transform[0])[None]
        joint = torch.load(self.plugin.resources["joint_regressor"], map_location="cpu", weights_only=True)
        if joint.is_sparse:
            joint = joint.to_dense()
        joint = joint.float()
        if joint.shape != (21, 595) or not bool(torch.isfinite(joint).all()):
            raise ValueError("Released joint-regressor topology changed")
        root = joint[12] / joint[12].sum()
        size = torch.tensor([w, h], dtype=torch.float32).repeat(t, 1)
        camera_k = torch.from_numpy(arrays["K"]).float()
        ids = torch.arange(t); valid = torch.ones(t, dtype=torch.bool)
        allowed = torch.ones(t, 595, dtype=torch.bool)
        calibration = {"K": camera_k, "image_size": size, "frame_ids": ids, "frame_valid": valid, "allowed_mask": allowed}
        evidence = self.plugin(torch.from_numpy(np.stack(frames)), calibration)
        return ObservationBundle(clip_id=source.stem + "-" + source_hash[:12],
            person_id=self.config.get("person_id", "single_primary_person"),
            source_group=self.config.get("source_group", source_hash), uv=evidence.uv,
            confidence=evidence.confidence, reliable_visible=evidence.reliable_visible,
            K=camera_k, T_camera_from_world=transform, image_size=size,
            timestamps=torch.tensor(times, dtype=torch.float64), frame_ids=ids, frame_valid=valid,
            root_weights=root, features=evidence.features, rgb_paths=tuple(paths), joint_regressor=joint,
            metadata={"protocol": "real_rgb_component_extraction", "coordinate_system": "first-camera-relative world",
                "timestamp_source": "decoded_video_pts", "timestamps_verified": True,
                "camera_source": self.config["camera_source"],
                "diagnostic_only": self.config["camera_source"] == DIAGNOSTIC_CAMERA_SOURCE,
                "maximum_frames": self.config.get("maximum_frames"), "camera_sha256": _sha(self.config["camera_file"]),
                "video_sha256": source_hash, "topology": "released_lod6_595",
                "topology_sha256": _sha(self.plugin.resources["joint_regressor"]),
                "upstream_commit": self.config.get("expected_commit", PINNED_UPSTREAM),
                "reliability_source": evidence.reliability_source, "reliability_is_diagnostic": True,
                "natural_visibility_verified": False, "person_protocol": "single_person_only",
                "phmr_mode": self.config.get("phmr_mode", "feature_only"),
                "checkpoint_verification": self.plugin.weight_verification,
                "interpolated_boxes_are_observations": False,
                "minimum_detection_box_iou": float(self.config.get("minimum_detection_box_iou", .5)),
                "training_eligible": False, "extractor": self.masked_extractor.fingerprint()}).validate()


def factory(config):
    return ExternalRGBFrontend(config)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--preflight", action="store_true", required=True)
    parser.add_argument("--report")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    report = preflight(config)
    if args.report:
        path = Path(args.report); path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report["ready"] else 2)


if __name__ == "__main__":
    main()
