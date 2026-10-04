# MotionTTT repository instructions

This repository is an independent research project on video-specific adaptation for occluded human motion reconstruction. Use project concepts in filenames and APIs: observations, episodes, recovery, adaptation, motion, and evaluation. Do not transplant or rename third-party source code as project-owned code. Keep baseline integrations isolated, and record upstream source, revision, license, and citations.

The first implementation target freezes an external reconstruction backbone and adapts a small project-owned motion module. This is a proposed experiment, not a proven final method. Preserve source boundaries: training 3D labels belong in offline outer objectives; test-time updates use reliable test-video observations only. For synthetic masking, rebuild every affected input and baseline proposal from the masked evidence so hidden targets cannot leak through RGB features or guidance.

Use the kml-gpu-vt3 checkout at /kling_test/gen4/wuzihao08/MotionTTT as the main development tree. The shared storage is visible from other KML hosts, but run development and validation on vt3 unless the user directs otherwise. The local checkout follows `origin/main` after reviewed server commits. Do not commit datasets, licensed body models, weights, private credentials, baseline checkouts, or experiment media. Keep `.gitignore` current as new artifact directories appear. User instructions in the active task take precedence over these conventions.


Documentation lives in skills/plan, skills/reference, skills/debug and skills/validation. Use globally unique NNN_YYYYMMDD_topic.md filenames and keep the index at skills/000_20261004_index.md current. Existing IDs are stable; ordinary edits record update dates in the document rather than renaming it. This directory is Git-ignored and requires explicit server-to-local file synchronization. Keep historical experiment statements and dates intact when organizing documents.
