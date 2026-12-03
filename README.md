# PseudoLanguage-WAM

PseudoLanguage-WAM (World Action Model; code and checkpoint name: LaQ-AD) is a camera-only, end-to-end driving model built on the sparse-query single-decoder architecture of [HiP-AD](https://github.com/nullmax-vision/HiP-AD).
A Qwen2-VL-2B teacher is fine-tuned to answer geometric questions about the scene: object position, size, heading and speed, 1/2/3 s displacement, map geometry, intent and action tokens.
The student reads the teacher's cached hidden tokens through a gated cross-attention layer and treats them as pseudo-language sensor tokens; the teacher is never run inside the student's forward pass.
The teacher's geometric answers are also converted into a Gaussian scene, which is used in perception (C2, under evaluation) and in planning (C3).
The model outputs a planned trajectory and represents it as a sequence of action tokens.

![Architecture](docs/assets/architecture.png)

*Solid boxes: applied in the reported model. Dashed boxes: under evaluation (gate pending).*

## Contributions

- **C1: geometry-grounded teacher tokens.** The fine-tuned teacher's hidden tokens enter the student's shared query pool (detection, map, motion, planning) through gated cross-attention.
- **C2: teacher Gaussian scene for perception (under evaluation).** Current and future teacher geometry is turned into Gaussians and splatted into each camera view. A one-step MeanFlow model predicts and corrects camera features 1–3 s ahead from real past features, and the predicted views are fed into temporal perception (detection, tracking, map). Pre-registered screening is in progress. Earlier variants that refined boxes post hoc did not pass their gates, and no gain is claimed.
- **C3: teacher-guided diffusion planning.** The teacher Gaussian scene shapes the anchor noise for truncated-diffusion candidate generation, and teacher tokens drive candidate selection. The nuScenes selection stack passed its pre-registered gate, and the teacher-shuffle and teacher-off controls attribute part of the gain to the teacher.

## Results

| Benchmark | Metric | PseudoLanguage-WAM | HiP-AD (paper) |
|---|---|---|---|
| nuScenes val (perception) | detection mAP / NDS | 0.4248 / 0.5339 | 0.424 / 0.535 |
| nuScenes val (open-loop planning) | L2 (m) / collision (%) | 0.39 / 0.050 &dagger; | 0.56 / 0.07 |
| NAVSIM navtest | EPDMS | 91.08 | – |
| NAVSIM navhard | EPDMS | 36.03 | – |
| Bench2Drive, 220 routes (closed loop) | driving score / success rate (%) | 78.31 / 51.36 | 86.77 / 69.09 |

nuScenes and NAVSIM values are means over 3 seeds with a ResNet-50 backbone. The Bench2Drive value is the mean of the two teacher folds for the final GRPO model, and it is below HiP-AD in closed loop.
&dagger; The teacher prompt contains ego-state sentences (speed, acceleration, yaw rate), so this result belongs to the ego-status category and is not directly comparable to methods that do not use ego status.

## Qualitative results

**nuScenes (open loop, val scene-0268)**

![nuScenes](docs/assets/videos/nuscenes.gif)

**NAVSIM (navtest, one token)**

![NAVSIM](docs/assets/videos/navsim.gif)

**Bench2Drive (CARLA closed loop, route 25381)**

![Bench2Drive](docs/assets/videos/bench2drive.gif)

The clips are rendered from saved evaluation outputs. The nuScenes clip uses the seed-0 model with splat rescoring, which is an earlier planning selection than the one in the table. The NAVSIM clip uses the seed-0 model of the earlier 90.60 selection stack, and it shows one of the largest replacement-judge gains, so it does not represent average performance.
The nuScenes and NAVSIM (nuPlan/OpenScene) imagery comes from datasets licensed under CC BY-NC-SA 4.0. It is shown here for non-commercial research purposes, with attribution to Motional (nuScenes, nuPlan) and the OpenScene/NAVSIM authors. Bench2Drive frames are rendered in CARLA.

## Code layout

- `mmdet3d_plugin/`: model code. Language-to-query fusion lives in `models/decoder/language_fusion/` and the decoder in `models/decoder/`.
- `configs/`: mmcv-style configs for `nuscenes/`, `navsim/` and `b2d/`.
- `tools/`: training and evaluation (`train.py`, `test.py`), teacher token caching (`qwen_cache.py`, `qwen_cache_navsim.py`), MCMC target fine-tuning (`mcmc_sft/`), GRPO (`grpo_unified/`) and teacher training (`teacher*/`).
- `scripts/`: run scripts per dataset and stage.
- `bench2drive/`: Bench2Drive leaderboard and CARLA agents (`leaderboard/team_code/`).

Installation and usage: follow the HiP-AD setup (`requirements.txt`; compile `mmdet3d_plugin/ops`), then see `configs/` and `scripts/`. More detailed documentation will be added under `docs/`.

## Acknowledgements

This code builds on [HiP-AD](https://github.com/nullmax-vision/HiP-AD), [SparseDrive](https://github.com/swc-17/SparseDrive), [Bench2Drive](https://github.com/Thinklab-SJTU/Bench2Drive), [NAVSIM](https://github.com/autonomousvision/navsim), [nuScenes](https://www.nuscenes.org/) and [Qwen2-VL](https://github.com/QwenLM/Qwen2-VL). See `LICENSE`.

## Citation

A thesis describing this work is in preparation. A citation entry will be added later.
