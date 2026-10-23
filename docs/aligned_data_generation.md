# Generate aligned DINOv2 features

This package connects raw S3DIS point rows to registered Stanford2D3DS RGB views and saves teacher features that training can read directly. Keep raw data, model weights, and generated outputs under your chosen data directory.

## Install

Use Python 3.10 or newer and install PyTorch/torchvision for your CUDA environment, then run `pip install -e .`. The checked environment is Python 3.11, PyTorch 2.4.1, torchvision 0.19.1, and CUDA 12.4. A GPU is needed for practical DINOv2 extraction; geometry and cache reading also work on CPU.

## Inputs

Download links and the expected extracted layout are in the [README](../README.md#1-required-datasets).

- Raw S3DIS annotations: `Stanford3dDataset_v1.2/Area_3/office_10/Annotations/*.txt`.
- Registered Stanford2D3DS: `area_3/data/{rgb,depth,pose}`. XYZ comes from S3DIS, so the registered archive without XYZ is sufficient.
- A writable storage directory for room arrays, torch.hub weights, and aligned outputs.

Replace `/path/to/your/DB` with your own storage path:

```bash
export DB_ROOT=/path/to/your/DB
export S3DIS_RAW="$DB_ROOT/S3DIS/Stanford3dDataset_v1.2"
export STANFORD2D3DS_AREA3="$DB_ROOT/Stanford2D3DS/area_3"
export S3DIS_ROOM_CACHE="$DB_ROOT/pix2point/room_arrays/Area_3/office_10"
export ALIGNED_OUTPUT="$DB_ROOT/pix2point/teacher/Area_3/office_10"
export TORCH_HUB_DIR="$DB_ROOT/torch_hub"

python -m aligned_data prepare --raw-root "$S3DIS_RAW" \
  --room-id Area_3/office_10 --room-cache "$S3DIS_ROOM_CACHE"
python -m aligned_data build --config configs/aligned_data/office10.json
python -m aligned_data verify --cache-root "$ALIGNED_OUTPUT" \
  --room-cache "$S3DIS_ROOM_CACHE"
```

Raw annotation preparation currently supports Area 3. The package never downloads a dataset. Teacher extraction downloads the pinned official DINOv2-S model to `torch_hub` if its weights are absent. Configuration paths expand environment variables and `~`; relative paths use the config directory. Copy the example and set an explicit `room_id` for each room. If `split_path` is supplied, the room must belong to its `train_pool` and must not appear in `val` or `test`. Select training rooms before generation.

To run geometry and feature extraction separately:

```bash
python -m aligned_data geometry --config configs/aligned_data/office10.json
python -m aligned_data features --config configs/aligned_data/office10.json
```

Completed compatible stages can be reused. A conflicting or partial output is rejected so that it cannot be silently mixed with another configuration.

## What is computed

1. Read annotation files in class-name and numeric-instance order, preserving rows within each file. This fixes every original point ID before sampling.
2. Project raw metric XYZ with `camera_rt_matrix` and `camera_k_matrix`. Check positive camera depth, image bounds, and agreement with the registered depth map within 0.2 m. Depth PNG values are divided by 512; invalid values 0 and 65535 are excluded.
3. Run frozen `dinov2_vits14` on RGB resized to 518 × 518 with ImageNet normalization. The spatial feature map is 384 × 37 × 37.
4. Bilinearly sample features at visible point projections, average each point's valid view features, and L2-normalize the result. Save float16 targets and their validity/count arrays.

No room-angle correction is applied to raw XYZ. Features are gathered by original point IDs after sampling; normalized model coordinates are never used to redo the correspondence.

## Read the existing cache directly

```python
from aligned_data import AlignedTeacherCache

cache = AlignedTeacherCache(cache_root, room_cache=room_array_directory)
target = cache.gather(sampled_original_point_ids)
# target["teacher_features"]: float32 (N, 384)
# target["valid_mask"]: bool (N,)
# target["view_counts"]: uint16 (N,)
```

The arrays are memory-mapped. Requested IDs retain caller order, including duplicates. Use `valid_mask` for the distillation loss. A point without a visible view has a zero target and is excluded from that loss; it remains available for supervised training. A room without registered views cannot produce teacher targets.

| File | Contents |
|---|---|
| `teacher_features.npy` | N × 384 float16 targets |
| `valid_mask.npy` | N boolean flags |
| `view_counts.npy` | N uint16 observation counts |
| `point_ids.npy` | Original row IDs, int32 |
| `geometry/*.npz` | Visible point IDs, pixel coordinates, camera depth, depth residual |
| `feature_maps/*.npy` | DINOv2 spatial maps per view |
| `metadata.json`, `views.json` | Teacher settings, source identity, view lists, file hashes |

The reader checks point identity against the source room. `verify` also checks artifact hashes, counts, norms, and an independent feature-aggregation reference. Reordering the source points invalidates the cache even when the point count stays the same.

## Upstream source

The original [DINO in the Room](https://github.com/RWTHVision/ditr) files at revision `f66d1dadb82e97ded7750567a043e4783305b01c` are preserved under `src/aligned_data/_vendor/ditr`, together with their original LICENSE and SHA256 manifest. The geometry wrapper calls the preserved `points2image` helper. DINOv2 is loaded from the official repository at revision `7764ea0f912e53c92e82eb78a2a1631e92725fc8`.

## Check the package

```bash
export TMPDIR="$DB_ROOT/tmp/aligned-data-tests"
mkdir -p "$TMPDIR"
python -m unittest discover -s tests -v
```

Tests cover geometry, depth visibility, image-edge rounding, annotation ordering, source identity, cache sampling, teacher aggregation, and the command-line stages. The command above keeps test temporary files under your chosen data directory.
