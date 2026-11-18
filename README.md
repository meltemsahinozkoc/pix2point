# RGB robustness in DGCNN

DGCNN uses XYZ to find a point’s first neighbors. Later layers choose neighbors
using features that depend on RGB, so changing a point’s color can also change
which points it gets information from.

We compare a DGCNN trained from scratch with one pretrained on cached
DINOv2-S features from 18 Area 3 rooms and then fine-tuned with the same
labels. Both experiments below evaluate all points in the same 42 validation rooms.

[Run the November experiment](experiments/appearance/README.md) for the room
split, training commands, RGB conditions, and graph replay evaluation.

## Does distillation improve robustness to Gaussian RGB noise?

Both models used all 162 labeled training rooms, training seed 0 and no color
augmentation. Gaussian scores average three noise seeds at σ = 0.10. The drop
is clean mIoU minus noisy mIoU, in percentage points (pp).

| Model | Clean mIoU (%) | Gaussian mIoU (%) | Drop (pp) |
|---|---:|---:|---:|
| Scratch | 61.72 | 31.40 | 30.32 |
| Distilled | 61.63 | 31.22 | 30.41 |

**The two models showed similar drops for this training seed.** The distilled
model lost 0.09 pp more mIoU under Gaussian noise.

## Does reusing clean neighbors help on corrupted input?

We used one distilled checkpoint trained on 41 labeled rooms (25%), with
training seed 0 and color augmentation off. For each corruption (seed 0),
both passes used identical noisy RGB, XYZ and weights. Standard DGCNN recomputed
neighbors in layers 2 and 3. Clean graph replay reused the neighbor indices
those layers had chosen on clean RGB.

| RGB corruption | Standard DGCNN mIoU (%) | Clean graph replay mIoU (%) | Standard − replay (pp) |
|---|---:|---:|---:|
| Gaussian noise (σ = 0.10) | 29.11 | 24.35 | +4.76 |
| Channel gain (amplitude 0.40) | 31.48 | 31.35 | +0.13 |
| Spatial shading (amplitude 0.40) | 48.17 | 48.22 | −0.04 |

**Reusing clean neighbors lowered mIoU by 4.76 pp under Gaussian noise.**
Both scores were below this checkpoint’s clean-input mIoU of 50.38%.
The two graph choices gave nearly identical scores under channel gain and
spatial shading. Differences use unrounded scores.

**What remains open at 25% labels.** On 840 sampled clean validation blocks,
Distilled led Scratch in all three training seeds, by an average of 2.10 pp
with augmentation off and 1.58 pp with it. All 12 models finished training.
Only one has whole-room predictions for every RGB condition, so the matched
multi-seed comparison of corruption robustness is still open.

[November results by seed, graph replay, and split details](docs/results/2026-11-18/validation.md)

The earlier [fixed-block diagnostic](docs/graph_recompute.md) shows how to
change the second layer's graph and inspect the third layer on selected blocks.

In the [October pilot](docs/results/2026-10-21/REPORT.md), restricting neighbors
to 64 nearby candidates improved clean mIoU but increased the drop under
Gaussian noise. See the [pilot runbook](docs/friday_baseline_runbook.md) and
[official DITR baseline setup](docs/ditr_baseline.md) for the earlier experiments.
