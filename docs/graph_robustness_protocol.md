# Experiment protocol: graph rewiring under RGB corruption

Status: proposed pilot protocol, October 21, 2026. No real held-out result is
claimed here. Downloaded datasets and derived caches stay on NAS.

## Questions

**RQ1:** With identical DGCNN weights and corrupted input, how does replaying
clean-input graphs change held-out segmentation?

**RQ2:** Does restricting dynamic feature kNN to XYZ-local candidates improve
corrupted mIoU, and what is the clean mIoU cost?

Both hypotheses may fail. Predeclare standard deviation 0.10 as primary;
0.05/0.20 are secondary. The initial study is two models at the same 25% room
label budget and training seed. Broader budgets/seeds follow after the pilot.

## Graph policies

```text
dynamic:          N_l(i) = kNN_k(h_l(i), all points in the input block)
static_xyz:       N_l(i) = kNN_k(x_i, all points in the input block)
geometry_limited: C(i)   = kNN_64(x_i, all points in the input block)
                  N_l(i) = kNN_k(h_l(i), points in C(i))
```

Every first-layer graph is XYZ kNN. Use k=20, include self as in the inherited
model, and preserve all learned layers, dropout, classifier, and state-dict
layout. XYZ candidates are fixed within a forward pass. Their physical radius
depends on sampled-block density. Parameter counts match; computation may not.

## Training controls

- Train Areas 1, 2, 3, 4, and 6, excluding complete validation rooms.
- Validation: seeded 20% per training Area, rounded up while retaining training rooms.
- Labels: nested seeded 25%/100% **room** subsets; 25% rounded up.
- Pilot: 25% rooms, training seed 0, clean XYZRGB; no noise augmentation.
- Match initialization, room/sample RNG, batch/point counts, block/voxel sampling,
  optimizer, updates, widths, dropout, and clean-validation checkpoint selection.
- Area 5 stays untouched. The optional 100% condition is not a seed repeat.

State that the inherited model has 6-channel XYZRGB input, unlike 9-channel
reference S3DIS variants. The fixed unlabeled training pool is retained for
future distillation, but this first pilot performs no teacher pretraining.

## Corruption

For raw point `i` in room `r`, generate a stable seeded Gaussian vector once:

```text
rgb_noisy = clip(rgb_clean / 255 + sigma * epsilon[r,i], 0, 1)
sigma in {0, 0.05, 0.10, 0.20}; primary sigma = 0.10
```

Use the same draw across models/severities, indexed by raw point ID across
chunks and padding. Keep XYZ, labels, ordering, tiling, and batches fixed.
Reported sigma is before clipping. This is a synthetic stress test, not an
adversarial attack, camera benchmark, or teacher-target-noise experiment.
Correlated appearance changes and RGB-removal controls are useful next steps
before broad robustness or graph-specific claims.

## Same-checkpoint replay

| Condition | Input | Layer graphs |
|---|---|---|
| Clean | Clean XYZRGB. | Clean forward pass. |
| Corrupted | Fixed XYZ, corrupted RGB. | Corrupted forward pass. |
| Clean-graph replay | Identical corrupted input. | Indices from the clean forward pass of the same checkpoint. |

Replay intervenes on indices while allowing feature activations to change.
Recovery is evidence about this specific intervention, not a full causal
decomposition. Replay requires a clean counterpart and an extra forward pass:
label it **oracle diagnostic**, separate from deployable geometry-limited
performance and single-pass inference cost.

The model exposes graphs for future neighbor-overlap analysis; the baseline
runner does not yet produce graph-churn statistics. Do not report them as measured.

## Evaluation

Evaluate every annotation-derived point in every reserved validation room with
deterministic non-overlapping XY tiles and spatial chunks of 1,024 points.
Mask repeat-padding. No evaluation voxel thinning or random subsampling.
Verify covered points equal raw points in each room, then aggregate a single
13×13 confusion matrix; do not average block mIoUs.

Report clean/corrupted mIoU, per-class IoU, and
`drop(sigma) = mIoU(clean) - mIoU(sigma)` (multiply by 100 for percentage points).
Report oracle replay separately. Include room lists, label counts, updates,
selected epoch, seeds, class support, coverage, and elapsed time.

Classes with zero union have `IoU=null` and are excluded from macro mIoU;
predicted-only classes have IoU zero. Report the contributing class count.
This is a validation protocol, not a published Area-5 score reproduction.
A smaller drop alone can reward poor clean performance or ignoring RGB;
report absolute scores and all declared severities. One training seed does not
establish statistical robustness.

## Claims and next stage

Neither dynamic kNN, geometric constraints, nor color vulnerability is claimed
as new in isolation. A stronger contribution needs an evidenced interaction,
prior-work positioning, and repeated matched experiments.

Later compare graph policy × scratch/distilled pretraining with matched
fine-tuning. Teacher-target corruption would hold point input fixed and vary
cached supervision; current RGB perturbation does not substitute for that test.
