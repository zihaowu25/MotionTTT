# Test-Time Self-Supervised Learning for Motion Diffusion from Occluded Videos

This repository provides the official implementation of *Test-Time Self-Supervised Learning for Motion Diffusion from Occluded Videos*, a framework for reconstructing 3D human motion from partially occluded videos. Implemented with DuoMo and GENMO, the framework masks reliably observed body regions and uses the saved 2D observations as recovery targets to train video-specific low-rank fast weights within a frozen motion denoiser. The updated denoiser reconstructs motion from the original video while retaining the baseline root trajectory. An optional shared update basis can be learned from paired 3D motion labels during training.

The videos compare the frozen baseline with test-time training at several update counts and show per-frame errors against ground truth.

<table>
  <tr>
    <td width="50%"><video src="https://github.com/user-attachments/assets/46bf6cab-456e-4ff6-9fb1-f4a69db3eebf" width="100%" controls muted playsinline></video></td>
    <td width="50%"><video src="https://github.com/user-attachments/assets/2c1effc0-a276-4d5f-a4ac-5db0a696396f" width="100%" controls muted playsinline></video></td>
  </tr>
</table>

## Choose a backbone

| | DuoMo | GENMO |
| --- | --- | --- |
| Native model | Camera-stage estimation followed by world-space diffusion | GEM-SMPL diffusion with known camera extrinsics |
| Fast weights | Final world-denoiser block, 512 × 96 | Motion denoiser, 1024 × 96 |
| Online observations | 595 projected surface correspondences | 17 COCO keypoints |
| Online loss | Translation- and scale-aligned 2D recovery | Same recovery plus an unaligned visible-anchor term |
| Basis training | Smooth hidden-region 3D surface error | Equal weights on mean hidden and complementary region errors |
| Paper inference | 2 support views, 3 SGD updates, 50 sampling steps | 2 support views, 3 SGD updates, 50 sampling steps |

Both integrations return full world-space meshes. GENMO uses its native camera-space decoder and supplied extrinsics. Use a separate Python process for each backbone. World coordinates are in meters.

## Installation and weights

Use Linux with a CUDA-capable GPU. Start with the upstream environment for your chosen backbone, install its dependencies and pretrained assets, then install this package into the same environment. The shared package requires Python 3.10+, PyTorch 2.4+, NumPy and SciPy. A smaller CPU-only installation can run the shared unit tests. The backbones and RGB frontends have additional dependencies.

| Backbone | Source and tested revision | Assets |
| --- | --- | --- |
| DuoMo | [facebookresearch/DuoMo](https://github.com/facebookresearch/DuoMo), `cfc1cdc` | Camera and world checkpoints, mesh converter, SMPL-X bodies, and the upstream RGB frontends |
| GENMO | [NVlabs/GENMO](https://github.com/NVlabs/GENMO), `16bebf4` | GEM-SMPL checkpoint, native body models, YOLO, ViTPose and HMR2 frontend weights. Basis training also needs the 595-point SMPL-X mapping and the 21-joint regressor. |

Follow the upstream instructions for model and dataset access, notices and licensing. Keep their expected asset layout within each checkout, including any links their setup creates. Store weights and source videos outside version control.

Clone this repository and install the backend you plan to use. For GENMO, run

```bash
git clone --depth 1 https://github.com/zihaowu25/MotionTTT.git
cd MotionTTT
git clone --recurse-submodules https://github.com/NVlabs/GENMO.git third_party/GENMO
git -C third_party/GENMO checkout 16bebf4
# Complete the GEM-SMPL installation and asset setup in the upstream README.
python -m pip install -e .
cp configs/genmo.example.json configs/genmo.local.json
motionttt --help
```

For DuoMo use the DuoMo repository, the revision above, and `configs/duomo.example.json`. Edit the `paths` in your local configuration to point to your installation. Paths in configurations resolve relative to that configuration file. Raw manifests resolve their paths relative to the manifest. Relative output paths resolve from the current working directory.

## Prepare one video

A prepared case contains the deployment conditions and support views, their own frozen baseline predictions and the saved 2D observations. Supports must be constructed from pixels at preparation time. Use the deployment video itself, including any existing occlusion. Supply target-person observations produced from permitted video evidence.

When preparing DuoMo inputs on a multi-GPU host, expose one GPU per process with `CUDA_VISIBLE_DEVICES` (for example, `CUDA_VISIBLE_DEVICES=0 python scripts/data/prepare.py ...`). To prepare several clips in parallel, assign each process a different GPU and output file.

- **GENMO.** Supply a JSON object with `frames` (an ordered list of RGB image paths), `camera` (NPZ), `target_observations` (NPZ), and optionally `deployment_mask` and integer `seed`. The camera file contains `K[T,3,3]`, `T_camera_from_world[T,4,4]`, increasing integer `frame_ids[T]` and `timestamps[T]` in seconds. Person-association hints contain deployment-image pixel coordinates `uv[T,P,2]` and a boolean `allowed[T,P]`. A supplied occlusion raster has a boolean `mask[T,H,W]`. The frontend extracts the actual recovery targets from RGB.
- **DuoMo.** Supply `video` (a video file) or `frames` (ordered image paths) with a `camera` NPZ. The camera uses the same array names as GENMO, with the first frame defining the world origin and orientation. Optional arrays are boolean `frame_valid[T]` and `image_size[T,2]` in width–height order. A controlled clip can also specify a boolean `deployment_mask` NPY of shape `[T,H,W]`. Set `seed` and `support_seed` to reproduce sampling and support selection. The prepared `case.pt` can be moved and reused for Frozen, Fixed and Meta. Configure custom frontend weight locations with `paths.rgb_yolo`, `rgb_vitpose`, `rgb_phmr_dir` and `rgb_dense_dir`.

```bash
python scripts/data/prepare.py --config configs/genmo.local.json \
  --input data/clip.json --output cache/clip.pt --supports 2
motionttt infer --config configs/genmo.local.json --case cache/clip.pt \
  --mode fixed --output outputs/clip-fixed.npz
```

## Compare Frozen, Fixed and Meta

Frozen runs the native prediction with zero fast weights. Fixed runs video-specific SGD with a seeded orthonormal basis. Meta uses the same online procedure with a trained basis. For a paired comparison prepare the input once and reuse it. Inference does not take 3D labels.

```bash
bash scripts/inference/compare.sh configs/genmo.local.json cache/clip.pt \
  weights/genmo_seed11.npz outputs/clip
```

The script writes `frozen.npz`, `fixed.npz` and `meta.npz`. Each file contains `frame_ids`, `vertices_world[T,10475,3]`, `root_world[T,3]` and JSON `metadata`. Check the metadata for the number of applied updates and any frozen fallback. An existing prediction is protected against accidental replacement. Use the CLI's `--supports` and `--steps` for other budgets, preparing at least the requested number of supports.

A trained basis is a small, backbone-specific NPZ, separate from the native model weights. Use the basis produced by the training command below. If you already have a formal 1,024-update training checkpoint and its completion receipt, you can export it:

```bash
motionttt export-basis --backbone genmo --source weights/run/final.pt \
  --receipt weights/run/final.complete.json --output weights/genmo_seed11.npz
```

For historical DuoMo runs select the Meta-Historical checkpoint and its `receipt.json`. The exporter checks the recorded checksum, completion and tensor dimensions. The Fixed variant needs only the upstream assets.

## Train the shared basis

Prepare an ordered JSON **array** of training episodes. Each entry has the form
`{"split":"train","case":"cases/clip01.pt","labels":"labels/clip01.npz"}`.
Entries are read in order, including intentional repetitions. Supply enough valid episodes for the requested number of effective updates, plus replacements if support construction fails. Use separate schedules for separate seeds when reproducing different sampling orders. Inference and training read 3D labels through separate interfaces.

For DuoMo, the training NPZ contains the ordered `frame_ids`, `centered_mesh[T,595,3]` in meters and `hidden_valid[T,595]`. For GENMO, provide `frame_ids`, `mesh_world[T,595,3]`, `root_world[T,3]`, `label_valid[T,595]` and `hidden[T,595]`. GENMO can also read a training-only JSON with `labels` and `deployment_mask` paths and project the sparse labels into that raster. Surface order, root definitions, timestamps and cameras must match the prepared input.

```bash
motionttt train --config configs/genmo.local.json --manifest data/train-seed11.json \
  --output runs/genmo-seed11 --updates 1024 --seed 11 --supports 2 --steps 3
```

The trainer differentiates the post-update 3D loss through the self-supervised inner updates, then updates the shared basis with Adam (learning rate 0.0003, outer gradient clip 1). It saves the basis, optimizer, schedule position and random states after each episode. To continue an interrupted run, repeat its command with `--resume`. Inputs and settings are checked before resuming. A completed run writes `basis.npz`.

## Evaluate a controlled occlusion

```bash
motionttt evaluate --prediction outputs/clip-fixed.npz --labels data/clip-eval.npz \
  --output outputs/clip-fixed-pve.json
```

Provide matched `frame_ids`, full-mesh `vertices_world` in meters, full-mesh label `valid` (per frame or per vertex), unit-sum `pelvis_weights`, `K`, `T_camera_from_world` and a boolean `deployment_mask[T,H,W]`. The evaluator removes each body's own pelvis translation and reports mean vertex error in millimeters and vertex counts. Hidden and Clear partition valid in-image GT projections using the pixel mask. All includes valid out-of-frame vertices. An empty domain yields a JSON null for its error. These are per-clip errors. A paper-style source-equal average also requires grouping cases by source before averaging.

## Repository layout

```text
configs/                       localizable examples for each backbone
motionttt/ttt/                 fast-weight injection and 2D recovery updates
motionttt/backbones/duomo/     RGB preparation, sampling and shape conversion
motionttt/backbones/genmo/     RGB preparation, native decoding and meta-gradients
motionttt/                     CLI, portable bases, training, inference and PVE
scripts/data/                  prepare a clip
scripts/inference/             compare variants on one prepared clip
tests/                         small regression tests
```

To run the tests, install the test extras (`python -m pip install -e '.[test]'`) and run `python -m pytest -q`.
