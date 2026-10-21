# Experiment protocol

Executed protocol — October 21, 2026. All ten training runs and 53
full-validation endpoints completed. See the [results report](results/2026-10-21/REPORT.md).
The settings below were fixed before the corruption results.

## Questions

1. How does clean-graph replay change segmentation on corrupted RGB when the
   input and checkpoint stay fixed?
2. Does geometry-limited dynamic kNN improve corrupted mIoU, and what happens
   to clean mIoU?

The primary comparison uses `dynamic` and `geometry_limited`, with
`static_xyz` as a control. All use the same 25% labeled rooms and paired
training seeds 0, 1, and 2.
The primary RGB noise standard deviation is 0.10. Values 0.05 and 0.20 are
secondary settings.

## Graph policies

For a point with XYZ position x and layer feature h:

| Policy | Neighbors in later layers |
|---|---|
| `dynamic` | The k nearest points in feature space within the input block. |
| `static_xyz` | The k nearest XYZ points, reused from the first layer. |
| `geometry_limited` | The k nearest feature-space points among the 64 nearest XYZ candidates. |

All first-layer graphs use XYZ kNN. Use k=20 and preserve the inherited
self-neighbor convention, learned layers, dropout, classifier, and state-dict
layout. XYZ candidates stay fixed during a forward pass. Their physical radius
depends on the sampled block. Report elapsed time and parameter count.
Concurrent jobs prevent a fair architecture-speed comparison.

## Training controls

- Train on Areas 1, 2, 3, 4, and 6, reserving complete validation rooms.
- Reserve a seeded 20% of rooms per training Area, rounded up while leaving
  training rooms available.
- Select nested, seeded 25% and 100% labeled-room subsets from the remaining
  pool. Round the 25% room count up.
- Train on clean XYZRGB with no noise augmentation.
- Match initialization, room/sample RNG, batch size, point count, block/voxel
  sampling, optimizer, update count, widths, and dropout.
- Select checkpoints by clean validation mIoU.
- Keep Area 5 for final testing.

The current model takes six XYZRGB channels. Reference DGCNN S3DIS
implementations may use nine channels, so describe this difference when
reporting the baseline. Keep the full unlabeled training pool for future
distillation.

## RGB corruption

Generate one standard Gaussian vector per raw point and RGB channel, using a
stable room ID and noise seed:

`rgb_noisy = clip(rgb_clean / 255 + sigma * epsilon, 0, 1)`

Use sigma in {0, 0.05, 0.10, 0.20}. Reuse the same Gaussian draw across
models, chunks, and severities. Padding duplicates use the same raw-point draw.
Keep XYZ, labels, point order, tiles, and batches fixed.

Sigma describes noise before clipping. This is a synthetic stress test.
Later work can add correlated appearance changes and RGB-removal controls.

## Clean-graph replay

Use the same dynamic checkpoint in all three conditions:

| Condition | Input | Graph indices |
|---|---|---|
| Clean | Clean XYZRGB. | Computed from the clean input. |
| Corrupted | Fixed XYZ, corrupted RGB. | Computed from the corrupted input. |
| Replay | The same corrupted input. | Saved from the clean forward pass. |

Replay changes the graph indices while allowing feature activations to respond
to the corrupted input. Its result tests that intervention in this checkpoint.
It requires a clean counterpart and an extra forward pass, so report it as an
oracle diagnostic and include the extra cost.

The model exposes graph indices. The training/evaluation runner reports
segmentation metrics; `scripts/diagnose_graph_robustness.py` separately
measures neighbor Jaccard and semantic edge purity on fixed blocks.

## Validation

Evaluate every annotation-derived point in each reserved room:

1. Divide the room into non-overlapping XY tiles.
2. Shuffle each tile with a fixed room/tile seed, then make 1,024-point chunks.
   Each chunk gets points from across the tile instead of a narrow strip.
3. Repeat-pad short chunks and mask the added entries.
4. Check that each raw point is counted exactly once.
5. Aggregate one 13×13 confusion matrix across rooms.

Use all raw points during evaluation, without voxel thinning or random
subsampling. Compute metrics from the aggregate confusion matrix rather than
averaging block mIoUs. This validation procedure differs from published
multi-vote Area-5 protocols.

## Results to report

- Clean mIoU and per-class IoU.
- Corrupted mIoU at each declared severity.
- `drop(sigma) = mIoU(clean) - mIoU(sigma)`, expressed in percentage points.
- Replay mIoU for the same dynamic checkpoint and severity.
- Room lists, label counts, updates, selected epoch, seeds, class support,
  point coverage, and elapsed time.

A class with zero union has `IoU=null` and is excluded from macro mIoU.
A predicted-only class has IoU zero. Report `miou_class_count` alongside mIoU.

Show absolute scores together with the drop: a small drop can reflect poor
clean performance or low RGB reliance. Report all declared severities.
The current comparison uses matched training seeds 0, 1, and 2. Report the
mean and sample standard deviation across those runs, along with each seed.
Three seeds do not give a strong confidence claim. Corruption seed 0 is
shared, so this variability describes training seeds rather than repeated
corruption draws.

## Current evaluation set

The following conditions were fixed before any corruption results:

| Condition | Full-validation endpoints |
|---|---:|
| Three policies × three training seeds × clean/0.05/0.10/0.20 RGB noise | 36 |
| Dynamic clean-graph replay × three seeds × 0.05/0.10/0.20 | 9 |
| Geometry-limited replay at 0.10 × three seeds, supplementary | 3 |
| Static XYZ replay at 0.10, seed 0, invariant check | 1 |
| 100% room-budget dynamic, seed 0 × clean/0.05/0.10/0.20 | 4 |

These 53 endpoints use the same 42 validation rooms and 39,241,568 raw
points. The 100% run is a separate fixed-update control.

Graph diagnostics use a separate fixed sample: the first two sorted
validation rooms per training Area and the first two full, nonpadded blocks
per room. Report Jaccard and semantic edge purity with the sample scope;
they are not full-validation estimates.

## Later experiments

Compare graph policy × scratch/distilled pretraining under matched fine-tuning.
Teacher-target corruption needs an experiment that holds point input fixed
while changing cached supervision. RGB-input corruption alone cannot answer
that question.

## Analyses added around the pilot

Supplementary locality measurements use the exact saved diagnostic blocks to
report XYZ candidate membership and physical edge distances. All 60 rows
reproduce the base semantic edge counts.

After seeing the first seed-0 replay results, an exploratory analysis compared
G2/G3 indices saved from clean and noisy paths in all four combinations.
Mixed combinations keep those indices fixed; they do not recompute downstream
graphs. This uses the same 20,480-point sample and is reported separately from
the 53 full-validation endpoints. It does not change the original protocol.
