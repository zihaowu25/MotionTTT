# MotionTTT repository instructions

This repository is an independent research project on video-specific adaptation for occluded human motion reconstruction. Use project concepts in filenames and APIs: observations, episodes, recovery, adaptation, motion, and evaluation. Do not transplant or rename third-party source code as project-owned code. Keep baseline integrations isolated, and record upstream source, revision, license, and citations.

The first implementation target freezes an external reconstruction backbone and adapts a small project-owned motion module. This is a proposed experiment, not a proven final method. Preserve source boundaries: training 3D labels belong in offline outer objectives; test-time updates use reliable test-video observations only. For synthetic masking, rebuild every affected input and baseline proposal from the masked evidence so hidden targets cannot leak through RGB features or guidance.

Use the vt1 checkout as the main development tree. The local checkout follows `origin/main` after reviewed server commits. Do not commit datasets, licensed body models, weights, private credentials, baseline checkouts, or experiment media. Keep `.gitignore` current as new artifact directories appear. User instructions in the active task take precedence over these conventions.
