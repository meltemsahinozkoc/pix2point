# Aligned data generation

This branch creates **DINOv2-S teacher features for S3DIS points**, ready to use for distillation.

## What it does

1. **Find the matching pixels.** Use S3DIS XYZ and Stanford2D3DS camera parameters and depth to find where each 3D point is visible in the RGB images.
2. **Extract image features.** Run frozen DINOv2-S on those RGB images.
3. **Save features for each point.** Sample features at the matching pixels, average across visible views, and save a 384-dimensional teacher target for each matched point.

During distillation, DGCNN receives XYZ + RGB and learns to match these cached targets. DINOv2 and the geometry calculation run during preprocessing, so training reads the saved results directly.

## Install

Use Python 3.10+ with PyTorch and torchvision installed. A CUDA GPU is recommended for feature extraction.

```bash
git clone --branch aligned-data-generation --single-branch \
  https://github.com/meltemsahinozkoc/pix2point.git pix2point-aligned
cd pix2point-aligned
python -m pip install -e .
```

[`pyproject.toml`](pyproject.toml) defines the package, Python version, and dependencies. The install command reads it and makes `aligned_data` available in your Python environment.

## Generate a new cache

### 1. Required datasets

This example uses **Area 3, office_10**.

| Dataset | Download | Required files |
|---|---|---|
| S3DIS | [ETH download mirror](https://cvg-data.inf.ethz.ch/s3dis/) — select `Stanford3dDataset_v1.2.zip` | `Area_3/office_10/Annotations/*.txt` for XYZ, RGB, and labels |
| Stanford2D3DS | [Stanford Redivis dataset](https://sdss.redivis.com/datasets/f304-a3vhsvcaf) — select the Area 3 file in `no_xyz` (`area_3_no_xyz.tar`) | `area_3/data/rgb/`, `depth/`, and `pose/` |

For Redivis, sign in and complete the dataset access request if prompted. Only Area 3 is needed here. The `no_xyz` archive works because XYZ comes from S3DIS; see the [dataset authors' documentation](https://github.com/alexsax/2D-3D-Semantics#download).

Download and extract the archives to your storage so the inputs have this layout:

```text
/path/to/your/DB/
├── S3DIS/Stanford3dDataset_v1.2/
│   └── Area_3/office_10/Annotations/*.txt
└── Stanford2D3DS/area_3/data/
    ├── rgb/*.png
    ├── depth/*.png
    └── pose/*.json
```

Keep the original RGB/depth/pose filenames: the code uses them to pair each view. Use the original S3DIS XYZ coordinates for geometry, before any normalization or rotation.

### 2. Set your paths

Replace `/path/to/your/DB` with your own data directory. If your extracted folders are elsewhere, adjust the two input paths below.

```bash
export DB_ROOT=/path/to/your/DB

# Inputs: extracted dataset folders.
export S3DIS_RAW="$DB_ROOT/S3DIS/Stanford3dDataset_v1.2"
export STANFORD2D3DS_AREA3="$DB_ROOT/Stanford2D3DS/area_3"

# Outputs: prepared points, teacher targets, and downloaded model weights.
export S3DIS_ROOM_CACHE="$DB_ROOT/pix2point/room_arrays/Area_3/office_10"
export ALIGNED_OUTPUT="$DB_ROOT/pix2point/teacher/Area_3/office_10"
export TORCH_HUB_DIR="$DB_ROOT/torch_hub"
```

`S3DIS_RAW` must contain `Area_3/`; `STANFORD2D3DS_AREA3` must contain `data/`. The output directories are created by the code.

### 3. Prepare points, align images, and extract features

Run from the repository root, in the same shell where you set the paths:

```bash
# Create room arrays and stable point IDs from raw annotations.
python -m aligned_data prepare --raw-root "$S3DIS_RAW" \
  --room-id Area_3/office_10 --room-cache "$S3DIS_ROOM_CACHE"

# Match points to image pixels and check visibility using depth.
python -m aligned_data geometry --config configs/aligned_data/office10.json

# Run DINOv2-S and save the teacher features for matched points.
python -m aligned_data features --config configs/aligned_data/office10.json

# Check point identity, cache files, and feature aggregation.
python -m aligned_data verify --cache-root "$ALIGNED_OUTPUT" \
  --room-cache "$S3DIS_ROOM_CACHE"
```

[`office10.json`](configs/aligned_data/office10.json) reads the exported paths and uses `room_id: Area_3/office_10` and `device: cuda:0`. Change `device` if needed. Teacher weights download automatically into `TORCH_HUB_DIR` on first use.

For another room, change the room ID in both the `prepare` command and a copy of the config, and give that room its own `S3DIS_ROOM_CACHE` and `ALIGNED_OUTPUT`. Generate teacher targets for training rooms only. Use a fresh output directory when regenerating a shared cache.

## Read the cache

After generation, use the same `S3DIS_ROOM_CACHE` and `ALIGNED_OUTPUT` variables. If someone provides a completed cache, set these to its matching room-array and teacher-cache directories.

```python
import os
from pathlib import Path

import numpy as np
from aligned_data import AlignedTeacherCache

room_dir = Path(os.environ["S3DIS_ROOM_CACHE"])
cache = AlignedTeacherCache(os.environ["ALIGNED_OUTPUT"], room_cache=room_dir)

# Example IDs; replace with your block sampler's original room point IDs.
point_ids = np.arange(1024)
xyz = np.load(room_dir / "xyz.npy", mmap_mode="r")[point_ids]
rgb = np.load(room_dir / "rgb.npy", mmap_mode="r")[point_ids]
targets = cache.gather(point_ids)

teacher_features = targets["teacher_features"]  # (1024, 384), float32
valid_mask = targets["valid_mask"]              # (1024,), bool
```

**Keep the same point IDs for the student inputs and teacher targets.** IDs are row indices in the prepared room arrays. Reuse the reader per room and compute distillation loss only where `valid_mask` is true. Skip updates with no valid targets. Fine-tuning uses the room's `labels.npy`.

The completed Area 3 batch contains **16 teacher caches from 2,516 images**, covering **92.43% of points across 18 training rooms**. Its `index.json` lists each cache location; `hallway_5` and `storage_2` have no registered views. These data files are shared separately from Git.

## Main files

| Component | Purpose |
|---|---|
| [`rooms.py`](src/aligned_data/rooms.py) | Prepare XYZ, RGB, labels, and stable point ordering |
| [`geometry.py`](src/aligned_data/geometry.py) | Match 3D points to visible image pixels |
| [`teacher.py`](src/aligned_data/teacher.py) | Extract and sample DINOv2 features |
| [`pipeline.py`](src/aligned_data/pipeline.py) | Run preprocessing and save the cache |
| [`cache.py`](src/aligned_data/cache.py) | Read teacher targets by point ID |
| [`verify.py`](src/aligned_data/verify.py) | Check the generated cache |
| [`_vendor/ditr/`](src/aligned_data/_vendor/ditr) | Original DINO in the Room source files and LICENSE |

Keep `teacher_features.npy`, `valid_mask.npy`, `view_counts.npy`, `point_ids.npy`, and `metadata.json` together with the matching room arrays. Saved `geometry/` and `feature_maps/` support inspection and full verification.

See the [preprocessing guide](docs/aligned_data_generation.md) for output shapes, geometry settings, upstream revisions, and tests.
