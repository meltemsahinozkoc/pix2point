# RGB robustness: November validation results

These runs used a fixed S3DIS room split. Of the 204 rooms in Areas 1–4 and 6,
162 formed the training pool and 42 were held out for validation. The 25%
label budget used the same 41 training rooms for every model and seed.
Area 5 was reserved for testing. The proposed team split with Area 6 for
validation would require a separate run.

Scratch and distilled models used the same XYZRGB DGCNN and the last
checkpoint from 70 epochs of supervised training. Each distilled run
started from the same encoder pretrained on cached DINOv2-S targets from
18 Area 3 training rooms. Training seeds below refer to supervised training.

## Clean segmentation at 25% labels

mIoU (%) on 840 sampled validation blocks at epoch 70. Color augmentation
changes brightness and channel gains during training. Each row compares the
same seed and labeled rooms.

| Training seed | Scratch | Distilled | Scratch + augmentation | Distilled + augmentation |
|---|---:|---:|---:|---:|
| 0 | 52.58 | 55.73 | 52.93 | 55.04 |
| 1 | 52.82 | 54.60 | 52.32 | 54.29 |
| 2 | 52.27 | 53.63 | 52.84 | 53.47 |
| Mean | 52.56 | 54.65 | 52.69 | 54.27 |

The mean paired gains, computed before rounding, are +2.10 and +1.58
percentage points. Corrupted-input scores for the same pairs are needed to
measure how augmentation affects robustness. The full evaluation covers
clean RGB, Gaussian noise, brightness changes, channel gains, and spatial shading.

## Graph replay across 42 whole rooms

Both columns use the same corrupted RGB, XYZ, model weights, and point IDs.
In the first column the model recomputes neighbors in layers 2 and 3. In the
second it reuses those layers’ neighbor indices from a clean pass of the same
model. The first layer uses XYZ in both passes.

Distilled checkpoint `b25-s0-finetune-off`, training seed 0, augmentation off,
corruption seed 0. mIoU (%) pools all 38,168,625 original validation points.
The clean score on these points was 50.38%.

| RGB change | Recompute neighbors | Replay clean neighbors | Difference (pp) |
|---|---:|---:|---:|
| Gaussian noise (σ = 0.10) | 29.11 | 24.35 | +4.76 |
| Channel gain (amplitude 0.40) | 31.48 | 31.35 | +0.13 |
| Spatial shading (amplitude 0.40) | 48.17 | 48.22 | −0.04 |

Differences use unrounded scores. These values were checked against saved
point predictions. The evaluation stopped when its overlap check rejected
`0.99999994` for identical first-layer neighbors. The [current evaluator](../../../experiments/appearance/replay.py)
checks the neighbor indices directly. The remaining checkpoints
still need whole-room evaluation before comparing Scratch and Distilled
across training seeds.

## Earlier comparison with 100% of the training labels

A separate Scratch/Distilled pair used all 162 training rooms, supervised
seed 0 and no color augmentation. On the same 42 whole rooms, Gaussian noise
(σ = 0.10, averaged over three noise seeds) reduced Scratch mIoU from
61.72% to 31.40% and Distilled mIoU from 61.63% to 31.22%. The mIoU drops
differed by 0.09 percentage points for this pair. The two augmented 100%
reference runs stopped during epoch 34 of 70.
