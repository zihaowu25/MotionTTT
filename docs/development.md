# Development and attribution

## Code ownership

All top-level `motionttt` modules should describe this project's concepts, such as observations, episodes, recovery, adaptation, and evaluation. Do not copy a third-party source tree and rename its classes. If a baseline integration needs source changes, keep the diff or adapter isolated and document its upstream commit and license. Cite prior methods for their actual contributions.

The ignored `OpenSource/DuoMo` checkout is a separate Git repository with its own license. The ignored `reproduction/` directory contains baseline run records. Neither is a submodule or part of the MotionTTT history.

## Workstation roles

- vt1 `/kling_test/gen4/wuzihao08/MotionTTT`: authoritative development checkout; make, review, commit, and push changes here after bootstrap.
- GitHub private `main`: shared history and backup.
- Local `/Users/wuzihao/Data/Research/TTT/MotionTTT`: inspect and fast-forward pull using `scripts/sync_local.sh`.

On vt1, run `git status`, commit scoped source changes, and `git push origin main`. On the local machine, `bash scripts/sync_local.sh` refuses a dirty checkout and fast-forwards only. If branches diverge, inspect them rather than resetting either checkout.

## Research checkpoints

1. Audit actual dataset samples, masks, frame timing, and license conditions.
2. Verify synthetic-mask evidence cannot leak through precomputed features, proposals, boxes, or guidance.
3. Train a static residual module and retain it as a capacity control.
4. Meta-train video-specific updates with 3D supervision only in the outer loop.
5. Evaluate same-checkpoint no-update versus update, plus paired qualitative videos and full runtime.
6. Review attribution, code origin, submission anonymity, and release license before a CVPR submission or public repository change.
