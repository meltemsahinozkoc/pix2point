# Aligned data generation

This branch creates **DINOv2-S teacher features for S3DIS points**, ready to use for distillation.

## What it does

1. **Find the matching pixels.** Use S3DIS XYZ and Stanford2D3DS camera parameters and depth to find where each 3D point is visible in the RGB images.
2. **Extract image features.** Run frozen DINOv2-S on those RGB images.
3. **Save features for each point.** Sample features at the matching pixels, average across visible views, and save a 384-dimensional teacher target for each matched point.

During distillation, DGCNN receives XYZ + RGB and learns to match these cached targets. DINOv2 and the geometry calculation run during preprocessing, so training can read the saved results directly.

## Install

Use Python 3.10+ with PyTorch and torchvision installed.

```bash
git clone --branch aligned-data-generation --single-branch \
  https://github.com/meltemsahinozkoc/pix2point.git pix2point-aligned
cd pix2point-aligned
python -m pip install -e .
```

## Use the existing cache

The Area 3 cache is ready: **16 rooms, 2,516 images, and teacher targets for 92.43% of points across the 18 training rooms**. `hallway_5` and `storage_2` have no registered views; validation rooms are excluded.

Code is on GitHub; data and caches are on NAS. On the project server, set:

```bash
export S3DIS_CACHE_ROOT=/home/nas3/user/wooseok/DB/S3DIS/pix2point-cache
export ALIGNED_INDEX=/home/nas/user/wooseokkim/DB/Stanford2D3DS/pix2point/area3-v1/index.json
```

The index lists each room's cache location and status. Use its paths because `office_10` is stored separately from the other rooms. On another server, copy the data and update the paths in your copy of the index.

```python
import json
import os
from pathlib import Path

import numpy as np
from aligned_data import AlignedTeacherCache

room_id = "Area_3/office_10"
index = json.loads(Path(os.environ["ALIGNED_INDEX"]).read_text())
entry = next(r for r in index["rooms"] if r["room_id"] == room_id)
assert entry["status"] == "VERIFIED"

room_dir = Path(os.environ["S3DIS_CACHE_ROOT"]) / "rooms" / room_id
cache = AlignedTeacherCache(entry["root"], room_cache=room_dir)

# Example IDs; replace with your block sampler's original room point IDs.
point_ids = np.arange(1024)
xyz = np.load(room_dir / "xyz.npy", mmap_mode="r")[point_ids]
rgb = np.load(room_dir / "rgb.npy", mmap_mode="r")[point_ids]
targets = cache.gather(point_ids)

teacher_features = targets["teacher_features"]  # (1024, 384), float32
valid_mask = targets["valid_mask"]              # (1024,), bool
```

**Keep the same point IDs for the student inputs and teacher targets.** IDs are row indices in the prepared room arrays. Reuse the cache reader per room.

Compute distillation loss only where `valid_mask` is true; skip the update if a batch has no valid targets. Fine-tuning uses `labels.npy` from the room arrays.

## Generate a new cache

You need S3DIS annotations and Stanford2D3DS RGB, depth, and pose files. XYZ comes from S3DIS.

Follow the [generation guide](docs/aligned_data_generation.md#inputs) to set the NAS paths and prepare the room arrays. Then use the [example configuration](configs/aligned_data/office10.json):

```bash
python -m aligned_data build --config configs/aligned_data/office10.json
python -m aligned_data verify --cache-root "$ALIGNED_OUTPUT" \
  --room-cache "$S3DIS_ROOM_CACHE"
```

`build` computes geometry, extracts DINOv2 features, and saves the point targets. Use a fresh output directory when regenerating the existing shared cache. The guide also explains how to run geometry and feature extraction separately.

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

Each teacher cache contains `teacher_features.npy`, `valid_mask.npy`, `view_counts.npy`, `point_ids.npy`, and `metadata.json`. Keep these together with the matching room arrays. Saved `geometry/` and `feature_maps/` are available for inspection and full verification.

See the [preprocessing guide](docs/aligned_data_generation.md) for output shapes, geometry settings, upstream revisions, and tests.
