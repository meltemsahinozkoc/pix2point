# Pixels to Points (pix2point)

Distil frozen **DINOv2-S** features into a lightweight **DGCNN** for 3D semantic segmentation. This framework combines the original [DINO in the Room](https://github.com/RWTHVision/ditr) trainer, our precomputed teacher cache and Meltem's DGCNN.

## Pipeline

1. **Geometry:** project S3DIS points into registered Stanford2D3DS images and check depth visibility.
2. **Teacher cache:** extract DINOv2-S features, sample them at visible points, average views and L2-normalize. Save targets by original point ID.
3. **Distillation:** train DGCNN on XYZRGB blocks with masked cosine loss against cached targets.
4. **Fine-tuning and evaluation:** transfer the encoder, train with semantic labels and evaluate complete rooms. Scratch uses the same supervised settings with a fresh model.

DINOv2 runs during cache generation. Student training and inference use XYZRGB point clouds.

## 1. Install the data

Download and extract:

- **S3DIS:** `Stanford3dDataset_v1.2.zip` from the [ETH mirror](https://cvg-data.inf.ethz.ch/s3dis/). Use original coordinates, not `Aligned_Version`.
- **Stanford2D3DS:** `area_3_no_xyz.tar` from [Redivis](https://sdss.redivis.com/datasets/f304-a3vhsvcaf); login/access approval may be required. XYZ comes from S3DIS.

```text
/path/to/your/DB/
├── S3DIS/Stanford3dDataset_v1.2/Area_3/<room>/Annotations/*.txt
└── Stanford2D3DS/area_3/data/{rgb,depth,pose}/
```

Keep all 23 Area 3 rooms. See [extraction commands and folder checks](docs/cached_dgcnn_baseline.md#install-the-data).

## 2. Generate the cache

From this repository root, prepare a separate preprocessing checkout (Python 3.11; CUDA 12.4 wheels):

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

Setup downloads and checks **DINOv2-S**. Generation creates source arrays for 23 rooms and teacher caches for 21. `hallway_5` and `storage_2` have no matching camera-room names; neighboring-room images are not used.

Outputs: `$DB_ROOT/pix2point/room_arrays` and `$DB_ROOT/pix2point/teacher/Area_3/index.json`. See [cache details and reuse](docs/cached_dgcnn_baseline.md#generate-the-teacher-cache).

## 3. Train and evaluate

First follow the [pinned DITR environment setup](docs/cached_dgcnn_baseline.md#setup) and [cache/output path configuration](docs/cached_dgcnn_baseline.md#existing-data-and-cache-paths). Then run:

```bash
"$PYTHON" -m ditr_dgcnn train --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/distill.py"
export DISTILLED_ENCODER="$DISTILL_RUN/model/encoder_last.pth"
"$PYTHON" -m ditr_dgcnn train --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/finetune.py"
"$PYTHON" -m ditr_dgcnn train --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/scratch.py"
export SEGMENTATION_CHECKPOINT="$FINETUNE_RUN/model/model_best.pth"
export EVAL_RUN="$RUN_ROOT/evaluate-finetune"
"$PYTHON" -m ditr_dgcnn test --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/evaluate.py"
```

The supplied split uses **18 Area 3 training rooms and 5 validation rooms**, including the two rooms without teacher caches. Results include mIoU, per-class IoU and accuracy. [Scratch evaluation, resume and settings](docs/cached_dgcnn_baseline.md#training-scratch-and-evaluation) are in the runbook.

## Code map

| Location | Purpose |
|---|---|
| Separate `aligned-data-generation` checkout | Geometry, DINOv2-S features and aligned cache generation |
| `src/ditr_dgcnn/{cache,data}.py` | Cache lookup by point ID; training blocks and evaluation fragments |
| `src/ditr_dgcnn/{model,trainer,checkpoint,runtime}.py` | DGCNN, official DITR integration and encoder transfer |
| `src/ditr_dgcnn/{metrics.py,_vendor/}` | Evaluation metrics and preserved model/sampler source |
| `configs/cached_dgcnn/` | Room split and distillation, fine-tuning, scratch and evaluation configs |

Keep data, caches, weights and run outputs outside Git. For the team, earlier results, references and deadlines, see the [midterm overview](docs/midterm_overview.md) and [workplan](docs/workplan.md).
