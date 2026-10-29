# Cached DINO in the Room / DGCNN framework

This framework runs **cached distillation → encoder transfer → supervised fine-tuning → full-room evaluation**, plus a matched supervised **scratch** control. It uses the precomputed dense DINOv2-S targets and Meltem's preserved DGCNN. Student training never loads images or runs the teacher. Main's existing `src/distillation` implementation remains available; this adapter provides a separate route through the original DINO in the Room training framework.

## What is reused

| Component | Source |
|---|---|
| Trainer lifecycle, AdamW, cosine scheduler, cosine/cross-entropy criteria, full checkpoints, segmentation tester | Unmodified [DITR / Pointcept at f66d1da](https://github.com/RWTHVision/ditr/tree/f66d1dadb82e97ded7750567a043e4783305b01c) |
| DGCNN encoder, projection and segmentation heads, block sampler | Preserved Meltem source at `259b741f`; original files and hashes in `src/ditr_dgcnn/_vendor/` |
| Dense-target reader and stable point IDs | `ditr_dgcnn.cache` and `ditr_dgcnn.data` |
| Pointcept batch layout, masked targets, strict encoder transfer, empty-target skip | `ditr_dgcnn.model`, `checkpoint`, `trainer` |

DITR's image-based `DefaultDistiller` is replaced by the cache adapter. `CachedTrainer` subclasses the official trainer and changes only the empty-target step: it skips model, BatchNorm, optimizer and scheduler updates and logs `skipped_batch`. The preserved student receives XYZ + RGB, constructs its first kNN graph from XYZ and later graphs from learned features. It is not DITR's original PTv3 backbone.

## Install the data

Download **`Stanford3dDataset_v1.2.zip`** from the [S3DIS ETH mirror](https://cvg-data.inf.ethz.ch/s3dis/) and **`area_3_no_xyz.tar`** from [Stanford2D3DS / Redivis](https://sdss.redivis.com/datasets/f304-a3vhsvcaf). Redivis may require sign-in and access approval. Use original S3DIS v1.2 coordinates; the separate `Aligned_Version` is rotated and does not match the camera geometry used here. Keep all 23 Area 3 annotation folders and complete RGB, depth and pose folders:

```text
/path/to/your/DB/
├── S3DIS/Stanford3dDataset_v1.2/Area_3/<room>/Annotations/*.txt
└── Stanford2D3DS/area_3/data/
    ├── rgb/*.png
    ├── depth/*.png
    └── pose/*.json
```

XYZ comes from S3DIS, so the 2D dataset's `no_xyz` archive is sufficient. Check the top-level archive folders, then extract into your storage directory without removing path components:

```bash
export DB_ROOT=/path/to/your/DB
export DOWNLOAD_ROOT=/path/to/your/downloads
unzip -l "$DOWNLOAD_ROOT/Stanford3dDataset_v1.2.zip" | head -20
tar -tf "$DOWNLOAD_ROOT/area_3_no_xyz.tar" | head -20
mkdir -p "$DB_ROOT/S3DIS" "$DB_ROOT/Stanford2D3DS"
unzip "$DOWNLOAD_ROOT/Stanford3dDataset_v1.2.zip" -d "$DB_ROOT/S3DIS"
tar -xf "$DOWNLOAD_ROOT/area_3_no_xyz.tar" -C "$DB_ROOT/Stanford2D3DS"
```

The target folders are `S3DIS/Stanford3dDataset_v1.2/Area_3` and `Stanford2D3DS/area_3/data`. If an archive adds an outer wrapper directory, move its extracted dataset folder to match the layout above. The scripts use this layout and do not download datasets.

## Generate the teacher cache

From this training checkout, create a separate pinned preprocessing checkout and environment:

```bash
export PIX2POINT_ROOT="$PWD"
export DB_ROOT=/path/to/your/DB
export PREP_ROOT="$(dirname "$PIX2POINT_ROOT")/pix2point-aligned"
git clone --branch aligned-data-generation --single-branch \
  https://github.com/meltemsahinozkoc/pix2point.git "$PREP_ROOT"
git -C "$PREP_ROOT" checkout --detach c95092d66d54cf835fadbac62f23388a174a0542
python3.11 -m venv "$PREP_ROOT/.venv"
export PREP_PYTHON="$PREP_ROOT/.venv/bin/python"
"$PREP_PYTHON" -m pip install 'numpy<2'
"$PREP_PYTHON" -m pip install torch==2.4.1 torchvision==0.19.1 \
  --index-url https://download.pytorch.org/whl/cu124
PYTHON="$PREP_PYTHON" bash "$PREP_ROOT/scripts/setup_aligned_data.sh" "$DB_ROOT"
PYTHON="$PREP_PYTHON" bash "$PREP_ROOT/scripts/generate_area3.sh" "$DB_ROOT" --device cuda:0
```

The [PyTorch wheel command](https://pytorch.org/get-started/previous-versions/#v241) targets the checked CUDA 12.4 stack. Setup downloads pinned official DINOv2-S (`dinov2_vits14`, code `7764ea0f`), freezes it and checks a CPU forward pass. Weights and their setup record go under `$DB_ROOT/torch_hub/`.

Generation saves stable point rows, projects raw XYZ into cameras, checks depth visibility, extracts 384×37×37 image feature maps, bilinearly samples visible point features, averages views, L2-normalizes and verifies each cache. It processes the complete 23-room / 3,704-image input. It creates 21 teacher caches; `hallway_5` and `storage_2` have source arrays but no cache because the current selector uses matching camera-room names. Neighboring-room images are not used. Both rooms are held out in the supplied training split. Repeating generation reuses compatible completed rooms; conflicting or partial outputs fail for inspection.

```bash
export S3DIS_CACHE_ROOT="$DB_ROOT/pix2point/room_arrays"
export ALIGNED_INDEX="$DB_ROOT/pix2point/teacher/Area_3/index.json"
```

These paths connect the generated arrays and verified cache index to training. Keep the teacher arrays, metadata and `verification.json` together. For existing copied caches, rebase the index's `root` paths and preserve verified metadata bytes; see the runbook.

## Setup

Use Linux, Python 3.11, a CUDA GPU and a CUDA 12.4 toolkit/compiler for the pinned upstream extensions. The [official setup](https://github.com/RWTHVision/ditr/blob/f66d1dadb82e97ded7750567a043e4783305b01c/README.md#dependencies) uses `uv`; its [locked dependencies](https://github.com/RWTHVision/ditr/blob/f66d1dadb82e97ded7750567a043e4783305b01c/pyproject.toml) include PyTorch 2.4.1+cu124, torchvision 0.19.1+cu124, Pointops, FlashAttention, spconv and PyG. These imports remain necessary even though this student is DGCNN.

From this pix2point checkout, choose new local checkout/environment paths:

```bash
export PIX2POINT_ROOT="$PWD"
export DITR_ROOT=/path/to/ditr

git clone https://github.com/RWTHVision/ditr.git "$DITR_ROOT"
git -C "$DITR_ROOT" checkout --detach f66d1dadb82e97ded7750567a043e4783305b01c
# Creates the official checkout's .venv; CUDA 12.4 must already be available.
uv sync --locked --project "$DITR_ROOT" --python 3.11
export PYTHON="$DITR_ROOT/.venv/bin/python"
bash "$PIX2POINT_ROOT/scripts/setup_cached_dgcnn.sh" \
  --ditr-root "$DITR_ROOT" --python "$PYTHON" --install
```

The helper checks the exact revision and rejects tracked upstream edits. `--install` explicitly installs only this adapter into the selected interpreter, without upgrading dependencies. Omit `--install` to check an existing environment. It never selects a personal environment, installs CUDA, downloads datasets or builds teacher caches. A clean installation still needs the upstream CUDA extensions; the adapter's minimal wheel alone does not supply them.

## Existing data and cache paths

```bash
export DATA_ROOT=/path/to/your/DB
export S3DIS_CACHE_ROOT="$DATA_ROOT/pix2point/room_arrays"
export ALIGNED_INDEX="$DATA_ROOT/pix2point/teacher/Area_3/index.json"
export S3DIS_SPLIT="$PIX2POINT_ROOT/configs/cached_dgcnn/area3_18train_5val.json"
export RUN_ROOT="$DATA_ROOT/pix2point-runs/cached-dgcnn-seed0"
export DISTILL_RUN="$RUN_ROOT/distill"
export FINETUNE_RUN="$RUN_ROOT/finetune"
export SCRATCH_RUN="$RUN_ROOT/scratch"
export CUDA_VISIBLE_DEVICES=0
```

`S3DIS_CACHE_ROOT/Area_3/<room>/` (or the existing `rooms/Area_3/<room>/` layout) contains `xyz.npy`, `rgb.npy`, `labels.npy`, `instance.npy` and `metadata.json`. The source files must be the exact stable room arrays used to create the teacher cache. A dense cache directory contains `teacher_features.npy` (N×384 float16), `point_ids.npy`, `valid_mask.npy`, `view_counts.npy`, `metadata.json` and `verification.json`. The reader checks source identities, original row order, artifact hashes, validity and normalization before sampling targets.

The teacher index has a `rooms` list. Each requested training room needs a `VERIFIED` record with `room_id`, `root`, `metadata_sha256` and `verification_sha256`. For copied caches, save a new index with `root` values relative to that index, or absolute paths on your machine. Rebase only those index paths; preserve the cache metadata/verification bytes and matching source arrays. Training does not depend on old image paths stored as provenance. Do not regenerate features merely to change storage paths.

The [cache generation steps above](#generate-the-teacher-cache) use the separate, pinned preprocessing checkout.

## Training, scratch and evaluation

```bash
"$PYTHON" -m ditr_dgcnn train \
  --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/distill.py"

export DISTILLED_ENCODER="$DISTILL_RUN/model/encoder_last.pth"
"$PYTHON" -m ditr_dgcnn train \
  --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/finetune.py"

# Uses the same supervised settings with a fresh encoder and classifier.
"$PYTHON" -m ditr_dgcnn train \
  --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/scratch.py"

export SEGMENTATION_CHECKPOINT="$FINETUNE_RUN/model/model_best.pth"
export EVAL_RUN="$RUN_ROOT/evaluate-finetune"
"$PYTHON" -m ditr_dgcnn test \
  --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/evaluate.py"

# Evaluate the scratch checkpoint with the same full-room protocol.
export SEGMENTATION_CHECKPOINT="$SCRATCH_RUN/model/model_best.pth"
export EVAL_RUN="$RUN_ROOT/evaluate-scratch"
"$PYTHON" -m ditr_dgcnn test \
  --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/evaluate.py"
```

All output paths must be absolute. Use a new directory for each stage and each evaluation. Fine-tuning requires `DISTILLED_ENCODER` unless resuming; scratch and evaluation do not. Scratch never reads teacher targets. The encoder hook validates architecture and every encoder tensor/buffer, proves the classifier is unchanged, and records the checkpoint SHA256 in `encoder_transfer.json`.

To resume an interrupted stage, use the **same config and settings** and append `--options resume=True`. The last full `model/model_last.pth` is selected automatically; a missing checkpoint fails. An explicit `weight=/absolute/path/model_last.pth` can select another full checkpoint while resuming. Full resume restores model, optimizer and scheduler and skips encoder transfer. Encoder-only files are not full resume checkpoints. Do not extend a completed cosine schedule by changing the epoch count and restoring its old scheduler; declare a new experiment for a different horizon.

`supervised.py` is the common fine-tune/scratch configuration. For a controlled comparison, apply any overrides to both runs. Defaults: seed 0, 1,024 sampled blocks/epoch, batch size 8, 1,024 points/block, k=20, embedding width 1,024, AdamW learning rate 0.001 and weight decay 0.0001, cosine minimum learning rate 0.00001. Distillation uses masked cosine loss; supervised training uses 13-class cross-entropy. The reference horizons are 47 distillation epochs (6,016 scheduled steps) and 70 supervised epochs (8,960 steps), chosen from measured runtime in the historical run. Always override `epoch` and `eval_epoch` together. Keep `num_worker >= 1` because the upstream loader uses persistent workers.

## Split, metrics and outputs

The supplied Area 3 split has identical 18-room training membership for distillation, fine-tuning and scratch. Validation is `hallway_4`, `hallway_5`, `lounge_2`, `office_9`, `storage_2`; all five rooms are excluded from training. The two validation rooms without registered images need labels only. Area 5 is not used. Missing training targets fail by default rather than silently changing the comparison.

Fixed validation block samples select `model_best.pth`. The separate test command partitions every original room point into bounded spatial fragments and independently checks that each point appears exactly once. Small fragments are padded inside the model and trimmed before scoring. Full-room metrics differ from checkpoint-selection block metrics.

Outputs include resolved `config.py`, `run_manifest.json`, logs/TensorBoard events and official `model_last.pth`/`model_best.pth`; distillation also writes `encoder_last.pth`. Evaluation writes original-point predictions under `result/` and `metrics.json`: confusion matrix, per-class IoU, overall accuracy, point counts, `miou_13` (zero for absent-union classes) and `miou_present` (absent-union classes excluded), all on the 0–1 scale. Partial smoke samples cannot produce a full-room metrics report.

The historical adapter run at source `d929ef8` completed 47/70 epochs, transferred 48 encoder tensors, and evaluated all 4,346,392 points in these five validation rooms: 40.29394% mIoU (13 classes), 78.42558% overall accuracy. This is an Area 3 subset result, separate from the earlier main-branch pilot. The full scratch benchmark has not run for this DITR adapter.

## Tests

Run the shared team tests and adapter regressions inside the prepared upstream environment:

```bash
uv pip install --python "$PYTHON" 'pytest>=8,<9'
PYTHONPATH="$PIX2POINT_ROOT/src:$DITR_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON" -m pytest "$PIX2POINT_ROOT/tests" -q
```

Tests cover point/cache identity, copied cache paths, masked losses, empty-target skipping, strict transfer, full-room coverage, scratch/config parity and resume protection. Keep datasets, weights, generated predictions and training logs outside Git.
