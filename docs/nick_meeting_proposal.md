# Nick's proposal: graph rewiring and RGB robustness

Independent discussion proposal for October 21, 2026.
Branch: `proposal/nick-geometry-robustness`.

## Research question and rationale

**How much does feature-space graph rewiring contribute to DGCNN segmentation
degradation under RGB corruption? Can restricting dynamic kNN to XYZ-local
candidate neighbors reduce that degradation while retaining clean performance?**

The current DGCNN builds its first graph from XYZ, then recomputes later graphs
from learned features. RGB corruption can change both **feature values** and
**which points exchange information**. Keeping XYZ fixed lets us study those
effects without also corrupting geometry. The
[DGCNN paper](https://arxiv.org/abs/1801.07829) motivates feature-space graphs
through semantic relationships over long spatial distances. Restricting those
edges could also hurt clean performance, so the benefit is not guaranteed.

Here, **RGB corruption means changing input RGB values**, not switching kNN
spaces between layers. XYZ-first and feature-space-later is the normal design:

```text
G1 = kNN(XYZ)                         # unchanged when only RGB changes
h1 = EdgeConv(concat(XYZ, RGB), G1)   # RGB can change these features
G2 = kNN(h1)                        # those changed features can rewire neighbors
```

Color sensitivity itself is already studied, including in a
[CVPR 2025 Workshop paper](https://openaccess.thecvf.com/content/CVPR2025W/XAI4CV/html/Ciprian-Sanchez_Explaining_3D_Point_Cloud_Semantic_Segmentation_Models_Through_Adversarial_Attacks_CVPRW_2025_paper.html).
Spatial graph constraints are not claimed as a new invention either. The
contribution to investigate is a **controlled analysis of graph rewiring and
its clean-performance/robustness trade-off in a compact student**. Publication
novelty and performance gains remain unverified.

This is Nick's own direction, separate from view selection and patch assignment.
The first experiment needs only S3DIS XYZRGB/labels, so it can produce a Friday
pilot without waiting for registered images or a teacher pipeline.

## A diagnostic before a method claim

Using the same trained dynamic DGCNN checkpoint and identical validation points:

1. Forward the clean input and record all three layer graphs.
2. Corrupt RGB, keep XYZ/labels unchanged, and evaluate normally.
3. Evaluate the identical corrupted input with the clean graphs replayed,
   keeping weights unchanged.

Recovery in step 3 would show that the graph intervention matters for the
measured degradation. No recovery is also possible. This is a controlled
diagnostic, not a complete causal decomposition. **Clean-graph replay is an
oracle control**, requiring the clean counterpart; it is not deployable.

## Proposed comparison

| Policy | First graph | Later graphs | Role |
|---|---|---|---|
| `dynamic` | XYZ kNN | Feature-space kNN within the input block. | Existing DGCNN baseline. |
| `geometry_limited` | XYZ kNN | Feature kNN among the 64 nearest XYZ candidates. | Primary intervention. |
| `static_xyz` | XYZ kNN | Reuse the first XYZ graph. | Optional control. |

Keep k=20 and all learned layers/parameter counts identical. Candidate neighbors
are block-local, not whole-room or fixed-radius neighborhoods. Equal parameter
and update counts do not establish equal runtime; report actual cost.

## Friday experiment

| Priority | Training | Evaluation |
|---|---|---|
| Required baseline | Clean XYZRGB, `dynamic`, 25% labeled training rooms. | Clean validation and Gaussian RGB corruption. |
| Primary comparison | Same clean data/initialization/update schedule, `geometry_limited`, same 25% rooms. | Identical raw points and corruption draws. |
| Mechanism control | No new training; reuse dynamic checkpoint. | Corrupted RGB with clean graphs replayed. |
| If time remains | `static_xyz` at 25%, or the 100% label-budget baseline. | Same protocol. |

Primary corruption severity: standard deviation 0.10 on RGB scaled to [0,1],
clipped after corruption. Prepared secondary severities are 0.05/0.20. Use the
same underlying per-raw-point Gaussian draw across models, chunks, and
severities. XYZ, labels, and evaluation batching remain fixed.
This is a synthetic stress test, not a benchmark of actual camera failures.

Freeze room manifests, label subsets, seeds, sample order, widths, optimizer,
update count, and **clean-validation** checkpoint selection. Hold out complete
validation rooms from Areas 1–4 and 6; keep Area 5 untouched. Initial settings:
30 epochs × 100 updates, batch 4, 1,024 points, Adam 0.001. These are pilot
settings, not convergence or paper-reproduction claims.

Report clean mIoU, corrupted mIoU, their difference, per-class IoU, full raw-point
coverage, and cost. A smaller drop with worse clean/absolute noisy mIoU is a
trade-off, not automatically an improvement. One seed is preliminary evidence.

## What the outcomes would mean

- **Replay helps; geometry-limited helps:** pursue graph constraints and repeat seeds.
- **Replay helps; geometry-limited does not:** rewiring matters, but this constraint is inadequate.
- **Replay does not help:** do not claim rewiring explains the failure.
- **Smaller drop but much worse clean mIoU:** report the cost explicitly.

See the [experiment protocol](graph_robustness_protocol.md) for controls and
the [runbook](friday_baseline_runbook.md) for executable commands.

## Connection to DINOv2 distillation

The variants preserve the student's 256-dimensional embedding, so we can later
compare the same graph policies under scratch and DINOv2-distilled pretraining.
That requires actual teacher training and matched fine-tuning experiments.
**RGB-input corruption is not teacher-target corruption.** The Friday pilot
does not establish robustness to bad correspondence or a distillation benefit.

The inherited one-batch overfit only checks implementation; synthetic smoke
results also do not measure S3DIS generalization. Only completed real-data runs
belong in the midterm results table.

## Deliverables and schedule

- **Wednesday:** agree on the independent question; freeze the protocol and finish NAS data setup.
- **Thursday:** parse data; complete dynamic 25%, then the matched geometry-limited run if feasible.
- **Friday:** evaluate clean/noisy/replay conditions; verify artifacts and write actual results/limitations.

The repository lists October 23, 11:59 PM ET as the midterm deadline
(October 24, 12:59 PM KST); confirm Canvas. Reuse the shared loader/model and
coordinate the training handoff with Sriram. Nick owns this experiment's
question, graph intervention, protocol, and analysis.

## One-minute meeting introduction

> My proposal is to study the student's graph rather than view selection.
> DGCNN recomputes neighbors from learned features, so unreliable RGB can change
> both the features and which points exchange information. I want to measure
> how much graph rewiring contributes to degradation with a same-checkpoint
> clean-graph replay control. Then I will compare the normal dynamic graph with
> feature kNN restricted to local XYZ candidates. The Friday pilot only needs
> S3DIS: two clean-trained models at the same label budget, evaluated on identical
> clean and corrupted validation points. Later we can test whether DINOv2
> distillation changes this effect, but the first experiment stands on its own.
