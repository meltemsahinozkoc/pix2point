# Pixels to Points (pix2point)

Distil frozen **DINOv2-S** features into **DGCNN** for S3DIS semantic segmentation. The pipeline uses the original [DINO in the Room](https://github.com/RWTHVision/ditr) trainer, our precomputed dense targets and Meltem's preserved model. Student training and inference use XYZRGB only.

## 1. Install the data

Download raw **`Stanford3dDataset_v1.2.zip`** from the [S3DIS ETH mirror](https://cvg-data.inf.ethz.ch/s3dis/) and all **Stanford2D3DS no_xyz areas** from [Redivis](https://sdss.redivis.com/datasets/f304-a3vhsvcaf): `area_1`, `area_2`, `area_3`, `area_4`, `area_5a`, `area_5b`, `area_6`. Use original S3DIS coordinates; the separate `Aligned_Version` does not match this raw-coordinate camera pipeline. The no_xyz archives supply RGB, depth and poses; XYZRGB points come from S3DIS. Dataset access may require sign-in.

```text
/path/to/your/DB/
├── S3DIS/Stanford3dDataset_v1.2/Area_<1..6>/<room>/Annotations/*.txt
└── Stanford2D3DS/<area_1|area_2|area_3|area_4|area_5a|area_5b|area_6>/data/
    ├── rgb/*.png
    ├── depth/*.png
    └── pose/*.json
```

[Extraction and existing-path instructions](docs/cached_dgcnn_baseline.md#full-s3dis-protocol) are in the runbook. Fresh setup needs Linux, Python 3.11, Git, a C++ compiler, an NVIDIA GPU/driver and CUDA 12.4 `nvcc`. Prepared interpreters can be reused without a compiler.

## 2. Edit the config and run

```bash
cp configs/cached_dgcnn/full_s3dis.env.example pipeline.env
# Edit pipeline.env using the table below.
bash scripts/run_cached_pipeline.sh all --config pipeline.env --dry-run
bash scripts/run_cached_pipeline.sh all --config pipeline.env
```

| Setting | What to edit |
|---|---|
| `DB_ROOT` **required** | Replace `/path/to/your/DB` with your absolute storage path. |
| `TEST_AREA` | Held-out area `1`–`6`; default `5` gives a **204-room training pool / 68 held-out rooms**. |
| `LABEL_PERCENT`, `SUBSET_SEED` | `25` or `100`; shared subset seed. Area 5 uses **51 or 204 labeled rooms**. Distillation uses the same pool in both cases. |
| `GPU_ID` | One physical GPU; processes see it as `cuda:0`. |
| `RUN_NAME` | A fresh experiment/fold name; outputs go under `DB_ROOT/pix2point-runs`. |
| `WORK_ROOT`, `CUDA_HOME` | Dedicated environments/DITR checkout; CUDA 12.4 toolkit for fresh builds. |
| `TRAIN_PYTHON`, `PREP_PYTHON`, input/cache paths | Optional overrides for prepared environments and assets. |
| Seed, epochs, batch, points, workers | Optional shared settings. Default distillation budget is 64 × pool size; supervised budget is 64 × labeled-room count. Validation uses 20 blocks per held-out room. |

`pipeline.env` is an ignored, trusted Bash file. Setup creates isolated environments, installs the pinned DITR dependencies and prepares pinned DINOv2-S weights. Preprocessing code is included in this checkout. Compatible existing assets are verified and reused; the launcher protects previous outputs and stops on errors.

| Command | Runs |
|---|---|
| `all` | setup → prepare → cache → split → distill → fine-tune → scratch → evaluate both |
| `setup` / `prepare` / `cache` / `split` | Software/teacher setup, all 272 source rooms, teacher targets, or one fold manifest |
| `train` | Distillation → fine-tuning → scratch |
| `distill` / `finetune` / `scratch` | One training stage; add `--resume` for its existing launcher run |
| `evaluate` | Full-point evaluation of both selected supervised checkpoints |

## Protocol and code

The full preset holds out one complete area. Distillation uses verified targets from the other five; fine-tuning and scratch share the selected 25% or 100% labeled subset. As in the [Pointcept area-holdout protocol](https://github.com/Pointcept/Pointcept/blob/main/configs/s3dis/semseg-pt-v3m1-0-base.py), validation checkpoint selection and final full-point reporting use the same held-out area. Labeled rooms are selected by a fixed hash ranking and rounded up; `SUBSET_SEED` is independent of training `SEED`. Distillation uses only training rooms with verified targets; every room without same-room registered views is explicitly listed in the split. Other custom splits remain disjoint.

Shared targets use frozen **DINOv2-S**, 518×518 images, **0.2 m** depth tolerance, **bilinear sampling**, and **view averaging followed by L2 normalization**. Mixed target policies are rejected. Transfer uses `encoder_last.pth`; supervised checkpoints use the best validation mIoU. Final reports include every point and record the actual evaluation seed and fragment settings.

**Raw rows → camera/depth visibility → DINOv2-S cache → masked distillation → encoder transfer → fine-tuning/scratch → full-point metrics.** Area 5 combines `area_5a` and `area_5b` with the official camera correction. Original point IDs, raw files and vendor code are preserved.

| Location | Purpose |
|---|---|
| `src/aligned_data/` | Source preparation, camera geometry, frozen teacher and verified caches |
| `src/ditr_dgcnn/{splits,protocol,metrics}.py` | Fold validation, split generation, full-point metrics and six-fold aggregation |
| `src/ditr_dgcnn/{cache,data,model,trainer,checkpoint,runtime}.py` | Cached targets, preserved DGCNN and official DITR training lifecycle |
| `scripts/run_cached_pipeline.sh`, `configs/cached_dgcnn/` | Launcher, editable presets and matched stage configs |

The original `pipeline.env.example` keeps the Area 3 configuration; use one epoch per stage for a short smoke test.

See the [runbook](docs/cached_dgcnn_baseline.md#full-s3dis-protocol) for individual commands, six-fold aggregation, legacy Area 3/custom presets and recorded results. Data, weights and outputs stay outside Git. Earlier team work is in the [midterm overview](docs/midterm_overview.md) and [workplan](docs/workplan.md).

## Area 5 results and follow-up objectives

All rows hold out Area 5, use seed 0 and subset seed 0, distil for 47 epochs, fine-tune for 70 epochs and report the **last** model on all 78,649,818 Area 5 points. All rows use the same labeled rooms, and every distilled row sees the same training blocks in the same order. Per-class IoU for every row is in [`results/area5_seed0/final_metrics.csv`](results/area5_seed0/final_metrics.csv).

| Method | 25% labels mIoU / mAcc / OA | 100% labels mIoU / mAcc / OA |
|---|---|---|
| Scratch | 38.47 / 46.17 / 76.44 | 44.40 / 51.30 / 80.91 |
| Basic DINOv2 distillation | 42.35 / 50.51 / 79.03 | 46.22 / 53.06 / 81.77 |
| Random view | 42.13 / 49.75 / 78.81 | 45.82 / 52.55 / 81.69 |
| Consistency | 42.13 / 50.27 / 79.35 | 46.55 / 53.68 / 81.70 |
| Bilinear | 41.93 / 49.61 / 79.11 | 45.89 / 52.40 / 81.63 |
| Patch reliability | 41.73 / 50.01 / 78.40 | 45.45 / 52.18 / 81.13 |
| Joint | **43.79** / **51.70** / 79.73 | 46.28 / 53.15 / 81.52 |
| RGB-D guided (follow-up) | 43.15 / 50.76 / 79.44 | 45.95 / 53.26 / 81.56 |
| Relation (follow-up) | 43.14 / 51.64 / **79.76** | **47.34** / **54.10** / **81.98** |
| Region (follow-up) | 41.32 / 49.20 / 78.45 | 46.34 / 53.08 / 81.29 |

Each number comes from a single seed. Saved checkpoints of one run move by up to 8.2 validation mIoU between consecutive checkpoints, so differences of about one point should be read as indicative.

The three follow-ups change only the distillation stage; fine-tuning and evaluation are unchanged. Settings follow the official code where it exists; the remaining choices are ours and are marked as such.

| Follow-up | Objective | Settings |
|---|---|---|
| RGB-D guided | Joint bilateral reweighting of the four bilinear patch weights by colour and depth similarity, `w_k ∝ b_k · exp(-‖I(u)-Ī_k‖²/2σc²) · exp(-(z-D̄_k)²/2σd²)` | σc = 0.1 (ours), σd = 0.2 m (ours, equal to the visibility tolerance); falls back to bilinear weights when the guided sum vanishes |
| Relation | Pair-wise term of Structured KD: squared difference of student and teacher cosine similarity over all valid point pairs in a block | Fully connected, weight 1:1 with the point cosine loss (Structured KD); one point per node (ours) |
| Region | SLidR superpixel-to-point InfoNCE between mean DINOv2 features of a SLIC superpixel and mean student outputs of its points | SLIC n = 150, compactness 6, σ = 3, τ = 0.07, region loss only (SLidR); one view per block, chosen by overlap (ours) |

| Location | Purpose |
|---|---|
| `src/patch_alignment/followup_targets.py`, `followup_regions.py` | RGB-D guided teacher targets and SLIC region caches |
| `scripts/followup_prepare.py` | Builds both follow-up caches |
| `src/ditr_dgcnn/followup.py`, `configs/cached_dgcnn/distill.py` | Relation and region losses inside distillation |
| `configs_exp/kt2_followup20261119b/` | Run configs used for the table (`kt2_followup20261119/` is an abandoned first attempt) |
| `scripts/kt2_followup_queue.py`, `scripts/main1_followup_queue.py`, `scripts/followup_ft100_all.sh` | Launchers used on the KT servers |
| `scripts/block_cache.py`, `src/ditr_dgcnn/block_cache.py` | Optional exact-replay block cache (`PIX2POINT_BLOCK_CACHE=dir:dir:dir`); unseen blocks fall back to normal sampling and 0.1% of cached blocks are re-checked |
| `configs_exp/kt_full_fresh20261108/`, `scripts/kt_*` | Configs and launchers for the Basic, Scratch and target-policy rows |

### Direct versus bilinear patch assignment

DITR (Sec. 3.1) assigns each point the feature of the patch it falls in ("direct") rather than interpolating between patches. `scripts/diag_patch_assignment.py` compares the two on Area 5 without training: a nearest-class-mean probe on the frozen DINOv2-S features. Bilinear is at least as good as direct in mIoU in all 21 strata. With one random view per point, mIoU rises from 38.6 (direct) to 40.6 (bilinear); with all views averaged, from 46.0 to 46.3. The full stratified report is [`results/area5_seed0/diag_patch_assignment_report.json`](results/area5_seed0/diag_patch_assignment_report.json).
