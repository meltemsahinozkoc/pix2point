# Pixels to Points (pix2point)

Distil frozen **DINOv2-S** features into a lightweight **DGCNN** for 3D semantic segmentation. This framework combines the original [DINO in the Room](https://github.com/RWTHVision/ditr) trainer, our precomputed teacher cache and Meltem's DGCNN.

## Final geometry study

`configs/final/study.json` declares scratch, DINO-only, geometry-only and joint DGCNN conditions with fixed 25%/100% labeled subsets. The Area-5 profile uses the same benchmark membership for validation-based checkpoint selection and subsequent evaluation. Student inputs are XYZRGB, with normals used as auxiliary targets.

Inspect the planned jobs and resolved configuration from the repository root.

```bash
PYTHONPATH="$PWD/src" python -m ditr_dgcnn.final plan
PYTHONPATH="$PWD/src" python -m ditr_dgcnn.final pretrain --dry-run
```

Execution paths require `--execute`. Final benchmark evaluation also requires `--confirm-benchmark`. The launcher below uses its existing Area-3 default.

## 1. Install the data

Download **`Stanford3dDataset_v1.2.zip`** from the [S3DIS ETH mirror](https://cvg-data.inf.ethz.ch/s3dis/) and **`area_3_no_xyz.tar`** from [Stanford2D3DS / Redivis](https://sdss.redivis.com/datasets/f304-a3vhsvcaf). Use original S3DIS coordinates, not `Aligned_Version`. Redivis may require login/access approval. Keep all 23 Area 3 rooms:

```text
/path/to/your/DB/
├── S3DIS/Stanford3dDataset_v1.2/Area_3/<room>/Annotations/*.txt
└── Stanford2D3DS/area_3/data/{rgb,depth,pose}/
```

See [extraction commands](docs/cached_dgcnn_baseline.md#install-the-data). Dataset access, the NVIDIA driver and CUDA toolkit are installed manually. A fresh training environment needs Python 3.11, Git, a C++ compiler, a CUDA GPU and CUDA 12.4 `nvcc`; an existing prepared training interpreter can be reused without a compiler.

## 2. Edit the config and run

```bash
cp configs/cached_dgcnn/pipeline.env.example pipeline.env
# Edit pipeline.env using the table below.
bash scripts/run_cached_pipeline.sh all --config pipeline.env --dry-run
bash scripts/run_cached_pipeline.sh all --config pipeline.env
```

| Setting in `pipeline.env` | What to edit |
|---|---|
| `DB_ROOT` **required** | Replace `/path/to/your/DB` with your absolute data/storage path. |
| `WORK_ROOT` | Dedicated checkouts and virtual environments; defaults under `DB_ROOT`. |
| `GPU_ID` | One physical GPU number, such as `0` or `2`. Inside the process it is `cuda:0`. |
| `RUN_NAME` | A new run name; outputs default to `DB_ROOT/pix2point-runs/RUN_NAME`. |
| `CUDA_HOME` | CUDA 12.4 toolkit directory when preparing a fresh training environment. |
| `SEED`, epochs, batch, points, workers | Optional controls; defaults are in the example. Supervised settings are shared. |
| `S3DIS_SPLIT`, `EVAL_SPLIT` | Optional explicit room manifest; evaluation uses `val` by default or `test` for final testing. |
| `TRAIN_PYTHON`, source/cache paths | Uncomment overrides to reuse prepared environments and verified assets; see the [runbook](docs/cached_dgcnn_baseline.md#pipeline-launcher). |

`all` prepares the pinned checkouts and separate virtual environments, sets up DINOv2-S, generates or reuses the cache, then trains and evaluates. Existing verified caches and prepared interpreters are reused. When a new environment is needed, missing `uv` is installed into an isolated tools environment. The launcher stops on the first failure and preserves existing output directories. `pipeline.env` is ignored by Git and is sourced as trusted Bash assignments.

| Stage command | Runs |
|---|---|
| `all` | setup → cache → distill → fine-tune → scratch → evaluate both |
| `setup` / `cache` | Prepare required software / generate or validate existing cache |
| `train` | distill → fine-tune → scratch |
| `distill` / `finetune` / `scratch` | One training stage |
| `evaluate` | Full-room evaluation of fine-tune and scratch checkpoints |

Replace `all` with a stage name to run it separately. Add `--dry-run` to print commands without running stages. Resume one existing launcher run with, for example, `finetune --config pipeline.env --resume`; keep its original settings. [Details and manual commands](docs/cached_dgcnn_baseline.md#pipeline-launcher) are in the runbook.

## Pipeline and code

**Geometry → DINOv2-S cache → masked cosine distillation → strict encoder transfer → supervised fine-tuning / scratch → full-room evaluation.** Points keep their original row IDs through projection and sampling. DINOv2 runs during cache generation; student training and inference use XYZRGB only.

The supplied split has **18 Area 3 training rooms and 5 validation rooms**. Generation produces 23 source rooms and 21 teacher caches. The two rooms without matching camera-room images, `hallway_5` and `storage_2`, are held out; neighboring-room images are not used. Evaluation reports mIoU, per-class IoU and accuracy over every room point. A [custom split](docs/cached_dgcnn_baseline.md#custom-room-splits) can use Areas 1–6 for supervised training and a smaller cached `distill_train` subset. Explicit test rooms stay separate from checkpoint-selection validation and write separate evaluation outputs.

| Location | Purpose |
|---|---|
| `scripts/run_cached_pipeline.sh`, `configs/cached_dgcnn/pipeline.env.example` | Pipeline launcher and editable settings |
| Separate pinned `aligned-data-generation` checkout | Geometry, frozen DINOv2-S features and verified cache generation |
| `src/ditr_dgcnn/{cache,data}.py` | Target lookup by point ID, sampled blocks and complete room fragments |
| `src/ditr_dgcnn/{model,trainer,checkpoint,runtime}.py` | Preserved DGCNN, original DITR lifecycle and encoder transfer |
| `src/ditr_dgcnn/{metrics.py,_vendor/}`, `configs/cached_dgcnn/` | Metrics, source provenance, split and shared stage settings |

Keep data, weights and run outputs outside Git. For earlier results, team details and deadlines, see the [midterm overview](docs/midterm_overview.md) and [workplan](docs/workplan.md).

## Final study: shared main split

All final conditions use Nick’s `s3dis-area-holdout` v2 manifest from main at `61549c9`. Set `S3DIS_SPLIT` or pass `--split-manifest`; private final-study manifests are removed. The 25% subset uses the shared hash ranking with subset seed 0. See [shared split setup](docs/final-common-split.md) for generation, reuse, and migration. The older cached launcher described above remains the Area-3 smoke workflow.
