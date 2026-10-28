"""CUDA rasterization of immutable meshes with the historical overlay material.

Vertices use OpenCV camera coordinates: x right, y down, z forward. No camera,
pose, scale or temporal fitting is performed. This optional renderer uses the
same area-weighted smooth normals and white-clay shader as motion_overlay_raster.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


class Perspective:
    """Drop-in render(v_camera, faces, K, width, height) interface."""

    def __init__(self, device="cuda:0"):
        from pytorch3d.renderer.mesh import rasterize_meshes
        from pytorch3d.ops import interpolate_face_attributes
        from pytorch3d.structures import Meshes

        self.device = torch.device(device)
        if self.device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("The optional mesh renderer requires CUDA")
        self.rasterize = rasterize_meshes
        self.interpolate = interpolate_face_attributes
        self.Meshes = Meshes
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.material = "historical_white_clay_smooth_normals_v1"
        self.backend = "pytorch3d_cuda_native_rasterization"

    @torch.no_grad()
    def render(self, v, faces, K, width, height):
        v = np.ascontiguousarray(v, dtype=np.float32)
        faces = np.ascontiguousarray(faces, dtype=np.int32)
        K = np.ascontiguousarray(K, dtype=np.float32)
        if v.ndim != 2 or v.shape[1] != 3 or faces.ndim != 2 or faces.shape[1] != 3:
            raise ValueError("Expected [V,3] vertices and [F,3] triangles")
        if K.shape != (3, 3) or width <= 0 or height <= 0:
            raise ValueError("Invalid camera or image dimensions")
        if not np.isfinite(v).all() or not np.isfinite(K).all():
            raise ValueError("Nonfinite camera geometry")
        if len(faces) and (faces.min() < 0 or faces.max() >= len(v)):
            raise ValueError("Triangle index outside immutable mesh")
        rgb = np.zeros((height, width, 3), dtype=np.uint8)
        mask = np.zeros((height, width), dtype=np.uint8)
        if not len(v) or not len(faces):
            return rgb, mask

        # Preserve the CPU reference's order of area-weighted normal accumulation.
        normals = np.zeros_like(v)
        tri = v[faces]
        cross = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        for j in range(3):
            np.add.at(normals, faces[:, j], cross)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

        # Rasterizer x/y are left/up NDC, with the shorter side spanning [-1,1].
        # u=x+0.5, v=y+0.5 map to exact CUDA rasterizer pixel-center locations:
        # x_ndc=(W-2*u)/min(H,W), y_ndc=(H-2*v)/min(H,W).
        project = np.empty_like(v)
        for j in range(3):
            project[:, j] = K[j, 0] * v[:, 0] + K[j, 1] * v[:, 1] + K[j, 2] * v[:, 2]
        z = project[:, 2]
        legal = np.isfinite(z) & (z > 1e-4)
        keep = legal[faces].all(axis=1)
        if not keep.any():
            return rgb, mask
        use_faces = faces[keep]
        ndc = np.zeros_like(v)
        ndc[:, 2] = 1
        scale = float(min(width, height))
        ndc[legal, 0] = (width - 2 * (project[legal, 0].astype(np.float64) / z[legal])) / scale
        ndc[legal, 1] = (height - 2 * (project[legal, 1].astype(np.float64) / z[legal])) / scale
        ndc[legal, 2] = z[legal]
        verts = torch.from_numpy(ndc).to(self.device)
        f = torch.from_numpy(use_faces.astype(np.int64)).to(self.device)
        mesh = self.Meshes(verts=[verts], faces=[f])
        pix, _, bary, _ = self.rasterize(
            mesh, image_size=(int(height), int(width)), blur_radius=0.0,
            faces_per_pixel=1, bin_size=None, max_faces_per_bin=max(10000, len(faces)),
            perspective_correct=True, clip_barycentric_coords=False,
            cull_backfaces=False, z_clip_value=None, cull_to_frustum=False,
        )
        face_normals = torch.from_numpy(normals[use_faces]).to(self.device)
        interp = self.interpolate(pix, bary, face_normals)[0, :, :, 0]
        valid = pix[0, :, :, 0] >= 0
        n = interp / interp.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        # Reference shade() flips camera-facing normals, not vertex geometry.
        n = torch.where((n[..., 2:3] > 0), -n, n)
        key = torch.tensor([-.35, -.55, -1.0], dtype=torch.float32, device=self.device)
        fill = torch.tensor([.7, .15, -.5], dtype=torch.float32, device=self.device)
        key /= key.norm()
        fill /= fill.norm()
        lit = .38 + .48 * (n * key).sum(-1).clamp_min(0) + .15 * (n * fill).sum(-1).clamp_min(0)
        spec = .08 * (-n[..., 2]).clamp_min(0).pow(25)
        albedo = torch.tensor([.90, .91, .93], dtype=torch.float32, device=self.device)
        color = (albedo * lit[..., None] + spec[..., None]).clamp(0, 1).pow(1 / 2.2) * 255
        # std::lround for nonnegative colors, rather than banker's rounding.
        color = torch.floor(color + .5).to(torch.uint8)
        color = torch.where(valid[..., None], color, torch.zeros_like(color))
        return color.cpu().numpy(), (valid.to(torch.uint8) * 255).cpu().numpy()


def _bbox(mask):
    y, x = np.where(mask > 0)
    return None if not len(x) else [int(x.min()), int(y.min()), int(x.max()), int(y.max())]


def _dimensions(input_record, case):
    import cv2
    paths = input_record.get("rgb_paths", [])
    if paths and Path(paths[0]).exists():
        image = cv2.imread(paths[0])
        if image is None:
            raise RuntimeError("Input RGB decode failed")
        return image.shape[1], image.shape[0]
    from motionttt.paths import rebase_dataset_references
    m = ROOT.parent / "datasets/MotionTTT/EMDB/prepared/evaluation_v1" / case["id"] / "input_manifest.json"
    info = rebase_dataset_references(json.loads(m.read_text()))
    if sha(info["video"]) != info["video_sha256"]:
        raise ValueError("Carrier RGB video SHA mismatch")
    cap = cv2.VideoCapture(info["video"])
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("Carrier video decode failed")
    return image.shape[1], image.shape[0]


def self_test(args):
    import sys
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(ROOT / "scripts"))
    from render_motion_overlay import Perspective as CPU
    from PIL import Image

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "GPU-45ccfd92-0ed2-769b-0c26-0aaaa5027a51":
        raise RuntimeError("Self-test is authorized only on physical GPU0 by exact UUID")
    cpu = CPU()
    gpu = Perspective(args.device)
    result = []
    source = ROOT / "assets/runs/ttt_support_count_v1"
    horizon = ROOT / "assets/runs/ttt_horizon_v1"
    choices = [("b01_bedlam_arm", "n08"), ("e01_emdb_P1", "n04")]
    for case_name, n in choices:
        folder = source / "predictions/duomo" / case_name / n
        record = json.loads((horizon / "predictions/duomo" / case_name / "input.json").read_text())
        binding = json.loads((folder / "binding.json").read_text())
        pred = folder / "k10.npz"
        side = json.loads(pred.with_suffix(".json").read_text())
        if sha(pred) != side["prediction_sha256"] or side["status"] != "ready":
            raise ValueError("Prediction sidecar binding mismatch")
        W, H = _dimensions(record, binding["case"])
        scale = args.max_image_edge / max(W, H)
        iw = max(2, round(W * scale) // 2 * 2)
        ih = max(2, round(H * scale) // 2 * 2)
        with np.load(pred, allow_pickle=False) as z:
            faces = z["faces"].copy()
            for t in [0, 60, 119]:
                T = z["T_camera_from_world"][t]
                v = z["vertices_world"][t] @ T[:3, :3].T + T[:3, 3]
                K = np.diag([iw / W, ih / H, 1]) @ z["K"][t]
                # Warm up the rasterizer; timing includes normals, transfers and shading.
                if not result:
                    gpu.render(v, faces, K, iw, ih)
                    torch.cuda.synchronize()
                start = time.perf_counter()
                cr, cm = cpu.render(v, faces, K, iw, ih)
                cpu_seconds = time.perf_counter() - start
                torch.cuda.synchronize()
                start = time.perf_counter()
                gr, gm = gpu.render(v, faces, K, iw, ih)
                torch.cuda.synchronize()
                gpu_seconds = time.perf_counter() - start
                ca, ga = cm > 0, gm > 0
                union = ca | ga
                common = ca & ga
                iou = float(common.sum() / max(1, union.sum()))
                delta = np.abs(cr[common].astype(np.int16) - gr[common].astype(np.int16))
                cb, gb = _bbox(cm), _bbox(gm)
                bbox_delta = max(abs(a - b) for a, b in zip(cb, gb)) if cb is not None and gb is not None else None
                item = dict(case=case_name, backbone="duomo", source_prediction=str(pred),
                    source_prediction_sha256=sha(pred), frame=t, source_frame=int(z["frame_ids"][t]),
                    width=iw, height=ih, mask_iou=iou, CPU_bbox=cb, GPU_bbox=gb,
                    bbox_max_pixel_difference=bbox_delta, common_pixel_count=int(common.sum()),
                    common_color_MAE=float(delta.mean()) if delta.size else None,
                    common_color_p99=float(np.quantile(delta, .99)) if delta.size else None,
                    common_color_max=int(delta.max()) if delta.size else None,
                    cpu_seconds=cpu_seconds, gpu_seconds=gpu_seconds,
                    passed=bool(iou >= .995 and bbox_delta is not None and bbox_delta <= 1
                                and delta.size and float(delta.mean()) <= 1.0))
                result.append(item)
                montage = np.concatenate([cr, gr, np.repeat(np.abs(cm.astype(np.int16) - gm.astype(np.int16)).astype(np.uint8)[..., None], 3, axis=-1)], axis=1)
                Image.fromarray(montage).save(out / f"{case_name}_f{t:03d}_cpu_gpu_mask.png")
                print("GPU_RENDER_CHECK", json.dumps(item), flush=True)
    import pytorch3d
    receipt = dict(schema="motion_overlay_cuda_equivalence_v1", complete=True,
        passed=all(x["passed"] for x in result), renderer_source_sha256=sha(__file__),
        cpu_source_sha256=sha(ROOT / "scripts/render_motion_overlay.py"),
        raster_source_sha256=sha(ROOT / "scripts/motion_overlay_raster.cpp"),
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        GPU_name=torch.cuda.get_device_name(torch.device(args.device)),
        torch_version=torch.__version__, pytorch3d_version=pytorch3d.__version__,
        perspective="OpenCV camera coordinates and original K; no geometry or camera fitting",
        near_plane="Drop any triangle with any vertex projected depth <= 1e-4, matching CPU reference",
        material=gpu.material, normals="Identical NumPy area-weighted accumulation; CUDA perspective-correct interpolation and shader",
        gates=dict(mask_iou_min=.995, bbox_delta_max_pixels=1, common_color_MAE_max=1.0),
        frames=result, measured_timing_scope="per frame including normals and transfer; first GPU warmup excluded",
        median_cpu_seconds=float(np.median([x["cpu_seconds"] for x in result])),
        median_gpu_seconds=float(np.median([x["gpu_seconds"] for x in result])),
        GPU_peak_allocated_GiB=torch.cuda.max_memory_allocated() / 1024**3,
        media={p.name:sha(p) for p in sorted(out.glob("*.png"))})
    p = out / "verification.json"
    q = p.with_suffix(".partial")
    q.write_text(json.dumps(receipt, indent=2) + "\n")
    q.replace(p)
    print("CUDA_RENDER_VERIFICATION", p, receipt["passed"], flush=True)
    return 0 if receipt["passed"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-image-edge", type=int, default=960)
    args = parser.parse_args()
    if not args.self_test:
        parser.error("This module exports Perspective; use --self-test to verify CPU equivalence")
    raise SystemExit(self_test(args))


if __name__ == "__main__":
    main()

