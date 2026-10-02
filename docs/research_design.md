# Research design

## Motivation

Monocular video motion reconstruction remains ambiguous under occlusion. Generic motion priors can maintain plausible movement, yet a particular video contains evidence about its subject, action rhythm, repeated motion, and displacement before and after an occlusion. Standard inference does not necessarily adapt its parameters to that evidence. A useful test-time learning rule should extract information from reliable visible observations without treating its own guesses in genuinely invisible regions as ground truth.

## Research question

Can structured recovery tasks built from reliable visible body-time regions improve held-out, truly occluded 3D motion after video-specific parameter updates, while preserving visible-region quality and keeping inference cost practical?

## Proposed method

Let `O` be reliable visible observations and `H` be genuinely missing observations. Sample an artificial structured mask `M` only from `O`. A predictor conditioned on `O \\ M` reconstructs observations in `M`; their saved measurements are self-supervised targets. Update a small set of fast parameters using this loss, then reconstruct the full video using the original `O`. Never use labels from `H` in the test-time update.

The first experimental design freezes the external backbone, adds a project-owned residual motion module, and learns a slow encoder plus fast-weight initialization offline. Offline episodes simulate a deployment occlusion `H`, update fast weights on separate visible regions, and use training-only 3D labels to test whether the update helps on `H`. Camera estimates remain fixed during adaptation. An optional later experiment can place fast weights inside a reconstruction backbone after the mechanism is validated.

Each synthetic mask must be applied consistently to 2D measurements, image evidence, derived features, backbone proposals, and any sampling guidance. A proposal computed from the complete input is not a valid proposal for a masked recovery task. Cache proposals by video, person, mask, backbone revision, and sampler configuration.

## Falsifiable claims and controls

1. Updating on structured visible-region recovery improves occluded 3D error over the same trained model with updates disabled.
2. The improvement survives evaluation on held-out videos and on real occlusions, not only synthetic masking.
3. Visible-region error and long-term root trajectory do not degrade materially.
4. Structured masking outperforms visible-only fitting and random masks under matched compute.
5. Total latency includes masked backbone proposals, feature extraction, adaptation, and final reconstruction.

The final title, contributions, benchmark protocol, and release license depend on experimental evidence and review. References to DuoMo and other prior work belong in related work and implementation attribution; they do not define this project's name or module hierarchy.
