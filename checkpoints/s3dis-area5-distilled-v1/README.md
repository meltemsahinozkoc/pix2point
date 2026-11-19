# Shared Area 5 encoder and splits

The shared DGCNN encoder was distilled from frozen DINOv2-S for 100 epochs on 199 rooms in S3DIS Areas 1, 2, 3, 4 and 6. Both splits use this encoder. The 25% split has 51 labeled rooms, the 100% split has 204, and both hold out all 68 Area 5 rooms. Fine-tuning starts with a new segmentation head.

### Fine-tune from the encoder

**1. Prepare S3DIS.** Use the original `Stanford3dDataset_v1.2.zip` and the [S3DIS folder layout](https://github.com/meltemsahinozkoc/pix2point/blob/main/README.md#1-install-the-data). From the repo root on `main`, copy `configs/cached_dgcnn/full_s3dis.env.example` to `pipeline.env`. Set `DB_ROOT`, `GPU_ID` and `LABEL_PERCENT` (25 or 100). Keep `TEST_AREA=5` and `SUBSET_SEED=0`. If you already have the environment and prepared room arrays, set their paths in `pipeline.env` and continue to step 2.

```bash
bash scripts/run_cached_pipeline.sh setup --config pipeline.env
bash scripts/run_cached_pipeline.sh prepare --config pipeline.env
```

**2. Unpack the shared encoder and prepare both splits.** Run this once from the repository root. The [ZIP](./s3dis-area5-distilled-v1.zip) comes with the checkout.

```bash
source ./pipeline.env
mkdir -p "$DB_ROOT/pix2point"
unzip -n checkpoints/s3dis-area5-distilled-v1/s3dis-area5-distilled-v1.zip -d "$DB_ROOT/pix2point"
"${PREP_PYTHON:-$WORK_ROOT/envs/preprocess/bin/python}" scripts/prepare_shared_splits.py \
  "${S3DIS_CACHE_ROOT:-$DB_ROOT/pix2point/room_arrays}" \
  "$DB_ROOT/pix2point/s3dis-area5-distilled-v1"
```

The helper checks each room's point arrays against the released split. It links matching files and writes a local copy when identical XYZ or RGB values use a different NumPy storage order. With freshly prepared S3DIS data, allow about 5.3 GB for those copies. Keep the original room arrays in place.

**3. Choose a label budget and run fine-tuning.** After step 2, add these lines at the end of `pipeline.env`.

```bash
SHARED_DIR="${DB_ROOT}/pix2point/s3dis-area5-distilled-v1"
DISTILLED_ENCODER="${SHARED_DIR}/distill/model/encoder_last.pth"
S3DIS_CACHE_ROOT="${SHARED_DIR}/local/room_arrays"
S3DIS_SPLIT="${SHARED_DIR}/local/splits/area5-label${LABEL_PERCENT}-subset0.json"
```

```bash
bash scripts/run_cached_pipeline.sh finetune --config pipeline.env
```

Change `LABEL_PERCENT` to switch budgets. To train a matched scratch baseline, use `scratch` with the same config. For the team’s fixed-epoch comparison, set `FINETUNE_CHECKPOINT` and `SCRATCH_CHECKPOINT` to each run’s epoch-70 `model/model_last.pth` before running `evaluate`.

### Run your own distillation

Experiments that change the teacher targets or the distillation stage need S3DIS and Stanford2D3DS. Follow the [GPU preprocessing guide](https://github.com/meltemsahinozkoc/pix2point/blob/main/README.md#2-edit-the-config-and-run). For the Area 5 protocol, use `CACHE_AREAS=train`. To match the shared encoder's training length, set `DISTILL_EPOCHS=100`.

The ZIP contains the encoder, its training settings and the two original split JSON files. The ZIP SHA-256 is `9188e99264410c2e2da01959607ff1767f779daef7e105d260a5e11b837fea39`.
