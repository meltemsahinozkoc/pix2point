# Run the RGB robustness experiment

We change the RGB of an S3DIS point cloud and keep XYZ, point IDs and labels
fixed. DGCNN chooses its first neighbors from XYZ. Its next two layers choose
neighbors from learned features, so their choices can change with RGB.

## Data and training split

| Stage | Rooms used in the November study |
|---|---|
| Distillation | 18 Area 3 rooms with aligned DINOv2-S targets. Every Distilled run starts from the same encoder. |
| Supervised training | 162 rooms from Areas 1–4 and 6. The 25% budget uses a fixed 41 of these rooms for every seed and both initializations. |
| Validation | 42 other rooms from the same five Areas. Training measures clean mIoU on 840 sampled blocks. The final robustness evaluator visits every point in these rooms. |
| Reserved test set | All 68 Area 5 rooms. The reported November robustness scores use validation rooms. |

The room IDs are in [split.json](split.json). The [team setup guide](https://github.com/meltemsahinozkoc/pix2point/blob/9657eefc5915352d5476cdc20ef0ca28a6652594/README.md)
explains where to download S3DIS and Stanford2D3DS and how to generate the
room arrays and teacher cache. Evaluation only needs the room arrays and a
supervised checkpoint.

## Set paths

Run from the root of this branch. Set `S3DIS_CACHE_ROOT` to the directory
containing `Area_1/` or `rooms/Area_1/`. Each room contains `xyz.npy`,
`rgb.npy`, `labels.npy`, `instance.npy` and `metadata.json`.

```bash
export DB_ROOT=/path/to/your/DB
export S3DIS_CACHE_ROOT="$DB_ROOT/pix2point/room_arrays"
export DITR_ROOT=/path/to/ditr
export S3DIS_SPLIT="$PWD/experiments/appearance/split.json"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export RUNS="$DB_ROOT/pix2point-runs/rgb-robustness"

# First-time setup for the original DITR environment (Linux, CUDA 12.4).
git clone https://github.com/RWTHVision/ditr.git "$DITR_ROOT"
git -C "$DITR_ROOT" checkout --detach f66d1dadb82e97ded7750567a043e4783305b01c
uv sync --locked --project "$DITR_ROOT" --python 3.11
export PYTHON="$DITR_ROOT/.venv/bin/python"
```

If you already have the pinned DITR environment, set `PYTHON` to its interpreter
and skip the clone and install commands.

## Train

**1. Prepare the shared encoder.** If you have the study's `encoder_last.pth`,
set `ENCODER` to its location and skip this step. Otherwise, point
`ALIGNED_INDEX` to the teacher cache covering the 18 rooms in the split and run
the original 47-epoch schedule on one GPU.

```bash
export ALIGNED_INDEX=/path/to/aligned/teacher/index.json
export DISTILL_RUN="$RUNS/distill"
"$PYTHON" -m ditr_dgcnn train --config-file experiments/appearance/distill.py
export ENCODER="$DISTILL_RUN/model/encoder_last.pth"
```

The archived November `encoder_last.pth` has SHA256
`b2a85ec521b5e21625dbbacd715e1001538e05f82d179e394e722e652700595f`.

**2. Train a matched pair.** Both runs use the same labeled rooms, seed and
70-epoch schedule. Fine-tuning loads the encoder and starts with a fresh
segmentation head. Scratch initializes the whole DGCNN from scratch.

```bash
exp=experiments/appearance
common=(--ditr-root "$DITR_ROOT" --rooms "$S3DIS_CACHE_ROOT" --budget 25 --seed 0 --augmentation off)
"$PYTHON" "$exp/train.py" "${common[@]}" --initialization scratch --output "$RUNS/s0-scratch-off"
"$PYTHON" "$exp/train.py" "${common[@]}" --initialization finetune --encoder "$ENCODER" --output "$RUNS/s0-distilled-off"
```

For the 12-model study, run both initializations at seeds `0`, `1`, `2`
with `--augmentation off` and `on`, using a new output directory each time.
Augmentation applies a random per-channel gain and brightness offset to RGB
during supervised training. The 100% option uses all 162 training rooms.
The last row of each run's `learning_curve.jsonl` gives the epoch-70 clean
block mIoU in `validation_value`. Compare Scratch and Distilled at the same
seed and augmentation setting, then average the three paired differences.

## Evaluate

Use `model_last.pth` from epoch 70. `normal` measures clean RGB and 20
corrupted inputs covering Gaussian noise, brightness, channel gain and spatial
shading. `graph` compares the same checkpoint with recomputed or replayed
neighbors under the three strongest seeded conditions.

```bash
eval_args=(--ditr-root "$DITR_ROOT" --rooms "$S3DIS_CACHE_ROOT"
           --checkpoint "$RUNS/s0-distilled-off/model/model_last.pth" --device cuda)
"$PYTHON" "$exp/evaluate.py" "${eval_args[@]}" --mode normal --output "$RUNS/eval-normal"
"$PYTHON" "$exp/evaluate.py" "${eval_args[@]}" --mode graph  --output "$RUNS/eval-graph"
```

For a quick check, add `--smoke` and choose a fresh output directory. This
runs the first full fragment and the shortest fragment of one validation room.
Omit `--smoke` to evaluate all 42 rooms. Use `--room Area_1/hallway_2` to
select a single validation room.
After an interruption, repeat the same evaluation command with `--resume`
to reuse completed rooms.

In `graph` results, the first letter names the input RGB and the second names
the RGB used to compute the neighbors. `C` means clean and `N` means noisy.
**Compare NN with NC** to see what changes when the same noisy input chooses
new neighbors or reuses its clean neighbors. CC is the clean reference. CN
applies the noisy neighbors to clean input.

`results.json` pools the per-class confusion matrix over the selected original
points and reports `miou13` on a 0–1 scale. Multiply `NN − NC` by 100 for
the difference in percentage points. Per-room `predictions.npz` stores
predicted classes in original point order. The [results by training seed and RGB condition](../../docs/results/2026-11-18/validation.md)
show which comparisons have finished.
