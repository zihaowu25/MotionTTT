# MotionTTT

An independent research implementation for video-specific adaptation in occluded human motion reconstruction.

The frozen external reconstruction backbone supplies a motion proposal. A project-owned motion module learns an initialization offline, copies its fast parameters for each test video, and updates those copies using recovery tasks made from reliable observations. Separate observations select the update or fall back to the static initialization. Test 3D labels are loaded only by the evaluation entry point.

## Implementation

- Typed observations, separate labels, fixed camera/time/root conventions.
- Structured H/O/V/M tasks, synchronized input sanitization, per-task proposals and verified caches.
- Body/temporal encoder, functional fast MLP, bounded centered mesh and root-step corrections.
- Supervised warm-up and full differentiable 1/3-step meta objectives.
- Test adaptation, independent checks, fallback, numerical motion export and paired evaluation.
- External backbone and RGB frontend adapters with explicit resource/protocol checks.

The mathematical debug pipeline and released-feature frozen backbone have run on vt3. Real RGB adaptation and formal benchmark improvements are not established. Check current evidence and remaining data/resource requirements in [implementation and debug](skills/debug/013_20261004_implementation_debug.md).

## Layout

```text
motionttt/    contracts, data, observations, backbones, models, losses,
              training, inference, evaluation and tracking
scripts/      data preparation, cache, training, reconstruction, evaluation and debug
configs/      portable JSON templates and ignored machine paths
skills/       research plan, module documentation and verification reports
assets/       ignored models, caches, environments, logs and previews
```

Third-party code stays outside this project, at the server's `open-source/DuoMo` checkout. Its source revision, weights and parameters are recorded by the provider. Datasets and licensed assets are not vendored.

## Development and bounded acceptance

The authoritative checkout is `/kling_test/gen4/wuzihao08/MotionTTT` on `kml-gpu-vt3`. Dataset files belong in `/kling_test/gen4/wuzihao08/datasets`. Local files are a server mirror.

```bash
cd /kling_test/gen4/wuzihao08/MotionTTT
assets/environments/pilot/bin/python scripts/debug_implementation.py \
  --output-dir '{assets_root}/runs/acceptance_new'
assets/environments/pilot/bin/python scripts/check_model_runtime.py
```

The first command uses small mathematical fixtures and a fixed short optimizer budget. The second selects one idle GPU and verifies full meta gradients at T=120, N=595, width=256. These commands test implementation and resource usage; they do not measure real human reconstruction quality. See [the plan](skills/plan/001_20261004_implementation_plan.md) for training and inference protocols.
