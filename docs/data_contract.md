# Data and episode contract

One sample is a continuous clip for one tracked person. Preserve source-video ID, person ID, source-motion ID, frame timestamps, frame validity, image dimensions, camera intrinsics, camera extrinsics with an explicit transform direction, detected 2D correspondences with fixed confidence, and a reliability mask. Training and evaluation labels are separate fields: sparse 3D mesh, derived joints, and root trajectory, all with a declared coordinate frame and validity mask.

The baseline interface must distinguish detector observations from projections of ground-truth geometry. Main test-time adaptation uses detector observations. Ground-truth 3D never enters test-time conditions, inner-loop losses, or update selection.

## Episode masks

- `H`: deployment occlusion, applied to all relevant input modalities. Training labels may still exist behind `H` for outer-loop supervision.
- `O`: observations that remain reliable after `H` is applied.
- `V`: reliable observations reserved for an independent adaptation check. They are removed from all inner-loop inputs and losses.
- `A = O \\ V`: adaptation-eligible observations.
- `M subset A`: artificial structured recovery target. The corresponding predictor receives only `A \\ M`.

The final prediction uses all original reliable observations `O`, so `V` and `M` are restored. The genuinely missing `H` stays missing. Confidence and hidden targets are frozen before updates. Derivative targets use only adjacent reliable original observations, never padded frames or a gap across `H` or `V`.

## Preparation rules

1. Split by source motion, original video, subject, and recording across views before drawing overlapping clips.
2. Preserve physical timestamps and real valid-frame masks; do not treat repeated padding as new motion.
3. Match the frame rate and coordinate conventions between images, 2D detections, 3D labels, and cameras.
4. Use one declared sparse-mesh topology and one root definition across all data sources.
5. Build and cache a masked backbone proposal from each masked input. Full-input proposals may only serve full-input tasks.
6. Record dataset licenses and access instructions. Keep dataset media, labels, body models, and pretrained weights out of Git.

Initial train data: eligible continuous BEDLAM video clips. AMASS may supplement motion-prior studies but has no real paired video evidence in the current loader. Keep EMDB, RICH, and EgoBody benchmark test splits disjoint from development, and report any use of their training splits explicitly.
