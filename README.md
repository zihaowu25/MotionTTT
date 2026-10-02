# MotionTTT

MotionTTT is a research project on video-specific adaptation for human motion reconstruction under partial and long-duration occlusion. The central question is whether reliable observations from one test video can teach a small motion module to reconstruct that video's unseen movement more accurately.

We study a two-level recovery problem: artificially hide part of the reliable visible evidence to form a self-supervised adaptation task, then test whether the adapted model improves 3D reconstruction in separate, genuinely missing regions. The work combines occlusion-aware task construction, a controlled update of video-specific parameters, and evaluation of both hidden-region accuracy and visible-region stability. These are research hypotheses, not established results.

## Research boundaries

- The method, implementation, experiments, and eventual paper are developed as an independent project. A name shared with a prior system does not make its architecture or claims ours.
- The initial backbone is a frozen external human-motion reconstruction model. DuoMo is one candidate backbone and a cited reference, kept under the ignored `OpenSource/` directory. No third-party source, checkpoints, licensed body models, datasets, or benchmark annotations are vendored into this repository.
- Offline training may use 3D labels in an outer objective. At test time, adaptation uses only observations available in the test video; test 3D labels are for evaluation only.
- A lower reprojection loss does not by itself establish better occluded 3D motion. We compare against the frozen backbone, a static module of the same capacity, and matched-compute alternatives.

## Repository layout

```text
motionttt/          Project-owned interfaces and future algorithm code
configs/            Portable configuration templates
docs/               Method, data, experiment, and attribution notes
scripts/            Reproducible project utilities
OpenSource/         Ignored third-party checkouts, including DuoMo
reproduction/       Ignored local baseline reports and media
data/               Ignored datasets, annotations, and checkpoints
```

The first code files contain only project-owned contracts. They do not implement or claim a working training or inference pipeline.

## Development

The primary checkout is on the vt1 server at `/kling_test/gen4/wuzihao08/MotionTTT`. New implementation, training, and debugging happen there. This local checkout follows `origin/main` using `scripts/sync_local.sh`; the script refuses to overwrite local modifications. GitHub is a private collaboration remote during research. The repository should be reviewed for licensed assets, attribution, and submission anonymity before any public release.

See [research design](docs/research_design.md), [data contract](docs/data_contract.md), and [development conventions](docs/development.md).
