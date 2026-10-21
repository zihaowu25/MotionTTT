# MotionTTT

An independent research implementation of video-specific test-time training for occluded human motion reconstruction.

For each video, reliable visible 2D observations define additional RGB masking and recovery tasks. Test-time training updates video-specific low-rank fast weights; the updated diffusion model then reconstructs the original input. Fast weights reset to zero between videos. Optional offline meta learning learns the update basis using training-only 3D labels. Test-time updates do not use 3D labels, and root translation stays frozen in the current pose-correction protocols.

## Backbone integrations

| Integration | Implementation | Experiment boundary |
| --- | --- | --- |
| DuoMo | Existing provider and experiment engines; stable export in `motionttt/backbones/duomo/` | Historical checkpoints, source bindings and results remain recoverable at their recorded commits. |
| GENMO / GEM-SMPL | `motionttt/backbones/gem/` and `motionttt/experiments/gem/` | Pinned full diffusion model, differentiable 50-step sampling, independent three-seed meta training and paired evaluation. |

Shared fast-weight, recovery-objective and episode utilities live in `motionttt/ttt/`. Backbone-specific conditioning, body representations and sampling remain separate. The DuoMo integration has not been entirely moved into this shared core.

GEM uses the official GEM-SMPL diffusion branch rather than substituting the GEM-X SOMA regression branch. Its current experiment lifts native camera-space predictions using known cameras and preserves the frozen prediction's pelvis translation. Raw diffusion and paired native-IK readouts are evaluated separately. This is a controlled adaptation protocol, not the official end-to-end GEM benchmark.

## Layout

```text
motionttt/ttt/                 shared recovery and fast-weight components; legacy utilities
motionttt/backbones/gem/       native GEM conditioning, sampling and decoding adapter
motionttt/backbones/duomo/     stable export of the historical DuoMo integration
motionttt/experiments/gem/    GEM preparation, meta learning, inference, metrics and media
scripts/                      finite experiment entrypoints and artifact verification
configs/                      portable configurations and ignored machine paths
skills/                       plans, experiment tables and verification documentation
assets/                       ignored models, caches, checkpoints, logs and media
```

## Environment and storage

The authoritative server checkout is `/kling_test/gen4/wuzihao08/MotionTTT`; the local checkout mirrors reviewed server commits. The active GENMO experiment uses `kml-gpu-vt2` with eight A800 GPUs.

```bash
source /kling_test/gen4/wuzihao08/activate_base.sh
cd /kling_test/gen4/wuzihao08/MotionTTT
python scripts/gem_ttt.py --help
```

All datasets belong under `/kling_test/gen4/wuzihao08/datasets/MotionTTT`. Models and experiment outputs belong under this repository's ignored `assets/` directory. Reuse verified immutable assets and keep dataset, model, prediction and review provenance. Do not recreate dataset aliases in the parent directory.

The finite GEM run is stored at `assets/runs/gem_ttt_v1`. Check its process exit receipts, final checkpoint sidecars and independent `postflight_complete.json` for completion; a queued stage or partial log is insufficient. Do not start a second coordinator for an active run. Numerical evaluation and actual image review precede final paper-table updates.

The ignored protocol document is `skills/plan/067_20261021_gem_ttt_execution_protocol.md`; the server's current experiment tables are `skills/reference/experiment.md`. These documents require explicit server-to-local synchronization. Earlier mathematical debug entrypoints remain available for their historical contracts and are not evidence of reconstruction quality.

## Third-party sources

Third-party code remains outside this repository, including `open-source/DuoMo` and `open-source/GEM`. Datasets, licensed body models, pretrained weights and media are not vendored. Each run records upstream revisions, configuration, asset hashes and input provenance.

- [GENMO / GEM official implementation](https://github.com/NVlabs/GENMO), **GENMO: A GENeralist Model for Human MOtion**, ICCV 2025. The pinned upstream code is distributed under the **NVIDIA OneWay Noncommercial License**; retain its `LICENSE` and `ATTRIBUTIONS.md` and follow the applicable model and third-party terms.
- [DuoMo paper](https://arxiv.org/abs/2603.03265), **DuoMo: Dual Motion Diffusion for World-Space Human Reconstruction**. Refer to the separately installed checkout for its upstream license and attribution.

Experimental gains, failure cases, source overlap and benchmark limitations must be reported from the corresponding completed run rather than inferred from this implementation overview.
