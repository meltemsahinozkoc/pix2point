# Graph rewiring and RGB robustness

This branch studies how DGCNN responds to RGB corruption in S3DIS semantic
segmentation.

**Does RGB corruption hurt segmentation partly by changing feature-space
neighbors? Can geometry-limited dynamic kNN reduce this effect?**

The first experiment uses S3DIS XYZRGB and labels. It compares three graph
policies on the same 25% labeled-room subset, with training seeds 0, 1, and 2:

| Model | How later layers choose neighbors |
|---|---|
| `dynamic` | kNN in the learned feature space, as in the current DGCNN. |
| `geometry_limited` | Feature-space kNN among the 64 nearest XYZ candidates. |
| `static_xyz` | Reuse the first XYZ graph in every layer. |

All policies use k=20 and the same learned layers.
**Clean-graph replay** evaluates the dynamic checkpoint on corrupted RGB while
keeping its clean-input graphs fixed. This helps test the effect of graph
rewiring. It requires the clean input, so it is an oracle diagnostic.

## Start here

1. [Meeting proposal](docs/nick_meeting_proposal.md): motivation and the Friday experiment.
2. [Runbook](docs/friday_baseline_runbook.md): environment, data preparation, training, and evaluation.
3. [Experiment protocol](docs/graph_robustness_protocol.md): settings, controls, and metrics.
4. [Setup checks](docs/setup_verification.md): what has been tested so far.

## Current setup

- The S3DIS loader and DGCNN are reused from `mso-explore@dd3bccd`.
- The branch adds room splits, NAS preprocessing, graph policies, scratch
  training, RGB corruption evaluation, and clean-graph replay.
- All 162 training-pool and 42 validation rooms are preprocessed on NAS.
- **73 tests passed**, including real-data and CPU/CUDA functional checks.
- Three policies × three training seeds are running at the 25% room budget.
  A single-seed 100% `dynamic` run provides a larger-budget control.
  Trained robustness results are pending.
- Datasets and preprocessing caches are stored under
  `/home/nas3/user/wooseok/DB`. Configs are in `configs_exp/nick-baseline/`.

RGB corruption changes input RGB values. It is different from correspondence
noise, where a 3D point receives the wrong 2D teacher feature. A later
experiment is needed to study that problem.

## Course project

Pixels to Points is a CMU 11-785 team project on transferring representations
from a frozen DINOv2-S teacher to a lightweight DGCNN student. The overall
pipeline is scratch training, feature-distillation pretraining, and supervised
segmentation fine-tuning. Inference uses XYZRGB point clouds without the teacher.

Training uses S3DIS Areas 1–4 and 6, with complete rooms reserved for
validation. Area 5 is the final test set. Label budgets are 25% and 100% of
training rooms. The 25% subset contains 41 rooms and 31.2% of training raw
points; it is a room budget. Distillation also needs registered Stanford
2D-3D-S images.

The graph experiment can start with the point-cloud data. The models retain
the per-point embedding interface for later DINOv2 distillation.

## Team

| Member | Initial responsibility |
|---|---|
| Meltem Sahin Ozkoc (`msahinoz`) | DGCNN, intermediate features, and 3D visualization. |
| Wooseok (Nick) Kim (`wooseokk`) | Data preparation, dataset management, and 2D–3D correspondence. |
| Minki Kim (`minkik`) | DINOv2 teacher and feature distillation. |
| Sriram Srini (`srirams2`) | Shared trainer, scratch baselines, and evaluation. |

See the [work plan](docs/workplan.md) for course milestones. This branch contains
a proposal for discussion; experiment assignments can be agreed at the meeting.

## References

- [Dynamic Graph CNN for Learning on Point Clouds](https://arxiv.org/abs/1801.07829)
- [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193)
- [DINO in the Room](https://arxiv.org/abs/2503.18944)
- [Joint 2D-3D-Semantic Data for Indoor Scene Understanding](https://arxiv.org/abs/1702.01105)
