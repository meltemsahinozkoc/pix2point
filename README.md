# Graph rewiring and RGB robustness

This branch studies how DGCNN responds to RGB corruption in S3DIS semantic
segmentation. The first experiment is complete: three graph policies, three
matched training seeds, and 53 full-validation evaluations.

**Does preserving clean neighborhoods help when RGB becomes unreliable?**

The initial idea was to restrict later feature-space kNN to local XYZ
candidates. The pilot did not support this as a robustness improvement:
clean performance improved, but the corruption drop grew. Replaying clean
neighbor indices on corrupted RGB also lowered performance in every dynamic
seed and severity.

## Results

25% labeled training rooms; mean ± sample SD across seeds 0, 1, and 2.
RGB Gaussian noise uses σ=0.10 as the primary severity. mIoU is in percent.

| Policy | Clean mIoU | Corrupted mIoU | Drop (pp) |
|---|---:|---:|---:|
| `dynamic` | 40.45 ± 0.26 | 27.61 ± 0.89 | 12.84 ± 0.71 |
| `geometry_limited` | 41.58 ± 0.44 | 27.87 ± 1.01 | 13.72 ± 1.14 |
| `static_xyz` | 41.23 ± 0.27 | 23.44 ± 4.35 | 17.78 ± 4.62 |

Dynamic clean-graph replay changes mIoU by **−8.23 ± 3.27 pp** relative to
ordinary corrupted inference at σ=0.10. It is an oracle diagnostic requiring
a clean counterpart, not a deployment method or performance upper bound.

![Robustness curves](docs/results/2026-10-21/media/figures/matched_seed_robustness.png)

The next question is how feature values and graph construction respond
together to appearance changes, and whether DINOv2 distillation changes that
response. Feature–graph compatibility is a hypothesis to test. These scratch
results do not establish a distillation result or publication novelty.

## Official DITR baseline

The [official PTv3 / D-DITR baseline](docs/ditr_baseline.md) passed real-data
and multi-GPU readiness checks. Full S3DIS fine-tuning started on October 23,
using the authors' released distilled checkpoint and Pointcept S3DIS data.
This is separate from the completed DGCNN pilot. The setup page records
what has been verified and whether a new baseline score is available.

## Read in this order

1. [Official DITR baseline](docs/ditr_baseline.md): current setup, execution status, and evaluation protocol.
2. [Results report](docs/results/2026-10-21/REPORT.md): findings, plots, interpretation, and limits.
3. [Meeting notes](docs/nick_meeting_proposal.md): motivation and a short meeting introduction.
4. [Experiment protocol](docs/graph_robustness_protocol.md): fixed settings and controls.
5. [Runbook](docs/friday_baseline_runbook.md): environment and reproduction commands.
6. [Verification](docs/setup_verification.md): implementation and completed-result checks.

## Graph policies

| Policy | How later layers choose neighbors |
|---|---|
| `dynamic` | Feature-space kNN within the input block. |
| `geometry_limited` | Feature-space kNN among the 64 nearest XYZ candidates. |
| `static_xyz` | Reuse the first XYZ graph in every layer. |

All first-layer graphs use XYZ kNN. Every policy uses k=20 and the same
983,181 learned parameters. RGB corruption changes input RGB values while
preserving XYZ and point identity. Correspondence noise instead changes
point-to-pixel/view assignments; it needs a separate experiment.

## Completed setup

- Reused the S3DIS loader and DGCNN from `mso-explore@dd3bccd`.
- Added room splits, NAS preprocessing, graph policies, scratch training,
  RGB corruption evaluation, clean-graph replay, and graph diagnostics.
- Cached all 162 training-pool and 42 validation rooms on NAS.
- Passed 73 tests and completed ten 3,000-update training runs: nine matched
  25% room-budget models and one 100% dynamic control at seed 0.
- Verified all 53 full-validation endpoints: 42 rooms, 39,241,568 raw points,
  13 classes, and exact checkpoint pairing. The DGCNN pilot did not use Area 5.
- Stored datasets and preprocessing caches under `/home/nas3/user/wooseok/DB`.
  Active experiment configs are in `configs_exp/nick-baseline/`.

## Course project

Pixels to Points is a CMU 11-785 team project on transferring representations
from a frozen DINOv2-S teacher to a lightweight DGCNN student. The overall
pipeline is scratch training, feature-distillation pretraining, and supervised
segmentation fine-tuning. Inference uses XYZRGB without the teacher.

The DGCNN pilot uses S3DIS Areas 1–4 and 6, with complete rooms reserved
for validation. The official PTv3 baseline instead follows the standard Area 5
evaluation protocol described in its setup guide. The 25% room budget contains
41 rooms and 31.2% of training raw points. Distillation needs registered
Stanford 2D-3D-S images and remains a separate deliverable. The graph policies
retain the per-point embedding interface for that work.

## Team

| Member | Initial responsibility |
|---|---|
| Meltem Sahin Ozkoc (`msahinoz`) | DGCNN, intermediate features, and 3D visualization. |
| Wooseok (Nick) Kim (`wooseokk`) | Data preparation, dataset management, and 2D–3D correspondence. |
| Minki Kim (`minkik`) | DINOv2 teacher and feature distillation. |
| Sriram Srini (`srirams2`) | Shared trainer, scratch baselines, and evaluation. |

See the [work plan](docs/workplan.md) for course milestones. The completed
pilot provides code and evidence for discussing integration with the team project.

## References

- [Dynamic Graph CNN for Learning on Point Clouds](https://arxiv.org/abs/1801.07829)
- [DINOv2](https://arxiv.org/abs/2304.07193)
- [DINO in the Room](https://arxiv.org/abs/2503.18944)
- [Joint 2D-3D-Semantic Data for Indoor Scene Understanding](https://arxiv.org/abs/1702.01105)
