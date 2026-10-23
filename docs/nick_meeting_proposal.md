# Graph rewiring and RGB robustness

Meeting notes and pilot results — October 21, 2026

## Research question

**Does RGB corruption hurt DGCNN segmentation partly by changing feature-space
neighbors? Can restricting those neighbors to local XYZ candidates help?**

I tested this question with S3DIS XYZRGB and labels, before using registered
images or DINOv2 teacher features.

All ten training runs and 53 full-validation evaluations are complete.
At primary RGB noise σ=0.10, geometry-limited gains 0.25 pp over dynamic,
compared with a 1.13 pp clean gain; its corruption drop is 0.88 pp larger.
Dynamic clean-graph replay lowers mIoU by 8.23 ± 3.27 pp across three seeds.

The initial robustness hypothesis is not supported by this pilot. The next
question is whether features and graph construction need to adapt together
when appearance changes. See the [results report](results/2026-10-21/REPORT.md)
for every severity, seed, figure, and limitation.

## Why this is worth testing

DGCNN uses XYZ kNN in the first layer and feature-space kNN in later layers.
This is its normal design. RGB corruption means changing input RGB values:

`G1 = kNN(XYZ)` → `h1 = EdgeConv(XYZRGB, G1)` → `G2 = kNN(h1)`

When RGB changes, G1 stays the same. EdgeConv uses all six XYZRGB channels,
so h1 can change and G2 can connect different points.

Feature-space neighbors can capture useful semantic relationships across
spatial distances, as described in the
[DGCNN paper](https://arxiv.org/abs/1801.07829). The question is whether those
connections become less useful when RGB is unreliable. Restricting them could
also remove useful connections, so we need both clean and corrupted results.

Color sensitivity has already been studied, including in a
[CVPR 2025 Workshop paper](https://openaccess.thecvf.com/content/CVPR2025W/XAI4CV/html/Ciprian-Sanchez_Explaining_3D_Point_Cloud_Semantic_Segmentation_Models_Through_Adversarial_Attacks_CVPRW_2025_paper.html).
The useful step is to intervene on graph indices while keeping the checkpoint
and corrupted input fixed. This tests that intervention, not a causal
decomposition of the total error. Publication novelty still needs a closer
related-work comparison and stronger evidence.

## Experiment

The primary comparison is dynamic versus geometry-limited, with static XYZ
as a control. All three use the same clean inputs and 25% labeled-room subset
with matched training seeds 0, 1, and 2:

| Policy | First-layer graph | Later-layer graphs |
|---|---|---|
| `dynamic` | XYZ kNN. | Feature-space kNN within the input block. |
| `geometry_limited` | XYZ kNN. | Feature-space kNN among 64 XYZ candidates. |
| `static_xyz` — control | XYZ kNN. | Reuse the first graph. |

Use k=20 and the same learned layers. Candidate neighbors come from the input
block. The models have the same parameter count, but runtime may differ.

Evaluate the selected checkpoints on clean and corrupted RGB. Keep XYZ,
labels, validation points, and noise draws fixed. The primary noise standard
deviation is 0.10 on RGB scaled to [0,1]; 0.05 and 0.20 are secondary settings.
Clip RGB to [0,1] after adding noise.

### Clean-graph replay

Use the same dynamic checkpoint for this diagnostic:

1. Run the clean input and save the graph indices from each layer.
2. Run the corrupted input normally.
3. Run the identical corrupted input with the saved clean graphs.

The difference between steps 2 and 3 tests the effect of replacing graph
indices while keeping the weights and corrupted input fixed. Replay requires
the clean counterpart, so it is an **oracle diagnostic**, not a deployment method.

| Result | Interpretation |
|---|---|
| Replay helps; geometry-limited also helps. | Repeat the experiment and investigate graph constraints further. |
| Replay helps; geometry-limited does not. | Rewiring matters in this test, but this constraint does not solve it. |
| Replay does not help. | Clean indices do not recover performance in this intervention; graph–feature interactions may matter. |
| Smaller noise-related drop, but much worse clean mIoU. | Report the trade-off alongside absolute corrupted mIoU. |

## Completed for Friday

- Matched scratch checkpoints for all three policies and seeds 0/1/2.
- Clean and corrupted validation mIoU, per-class IoU, and full-point coverage.
- The same-checkpoint clean-graph replay result.
- Configs, room lists, curves, checkpoints, and a short account of the findings.

The completed budget was 30 epochs × 100 updates, batch size 4, 1,024 points,
and Adam at 0.001. Select checkpoints by clean validation mIoU. Keep Area 5 for
final testing. Use matched training seeds 0, 1, and 2 to check consistency.
Report each seed and the mean ± sample standard deviation.

The static graph is a control for the two-model comparison. The 100% room
budget provides a separate fixed-update dynamic baseline.
The [runbook](friday_baseline_runbook.md) has the commands,
and the [protocol](graph_robustness_protocol.md) records the controls.

## Connection to distillation

The graph policies retain the student's 256-dimensional embedding interface.
We can later compare scratch and DINOv2-distilled models under the same graph
policies and fine-tuning settings.

These sources of error should stay separate:

| Term | Meaning |
|---|---|
| RGB corruption | Input RGB values change; XYZ and point identities stay fixed. |
| Correspondence noise | A point receives the wrong pixel/view feature, such as a chair point receiving a wall feature after a projection or visibility error. |
| Teacher-target ambiguity | Projection is correct, but a patch contains multiple objects or the teacher feature is ambiguous. |

The first experiment tests RGB corruption. Studying correspondence noise needs
registered views, teacher targets, and a separate controlled experiment.

## Meeting introduction

> I tested how DGCNN responds when RGB becomes unreliable. Restricting feature
> neighbors to local XYZ candidates improved clean performance, but did not
> reduce the corruption drop. Replaying clean graphs also made predictions
> worse across all three seeds. I want to understand how features and graph
> construction adapt together, then test whether DINOv2 distillation changes
> that response. The scratch baselines, paired evaluations, and plots are ready.

The repository lists the midterm deadline as October 23, 11:59 PM ET
(October 24, 12:59 PM KST). Confirm the submission time on Canvas.
