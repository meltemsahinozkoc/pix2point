# Aligned data generation

This branch prepares **DINOv2-S teacher features for S3DIS points**. It computes 2D-to-3D correspondence from registered camera geometry, extracts image features, and saves one teacher target per visible point.

If you want to train with the completed Area 3 cache, start with [Use the existing cache](#use-the-existing-cache). If you want to generate new outputs, follow [Generate a cache](#generate-a-cache).

## How the pieces fit together

```text
S3DIS annotations ────────────────> room arrays: XYZ, RGB, labels, point IDs
                                           │
Stanford2D3DS camera pose + depth ────────────┤
                                           ▼
                                  geometry + visibility
                                  point ID ↔ image pixel
                                           │
Stanford2D3DS RGB ──> frozen DINOv2-S ──> image feature maps
                                           │
                         sample features at matched pixels
                         average views, then L2-normalize
                                           ▼
                              per-point teacher cache
                                           │
                      training samples original point IDs
                                           ▼
                       XYZ + RGB ──> student ──> features
                                           │
                               compare with cached targets
```

**Geometry determines the correspondence; DINOv2 supplies the image features.** DINOv2 does not estimate the point-to-pixel matches.

Preprocessing runs before distillation. During training, the loader reads the point cloud and looks up cached targets using the same point IDs. It does not need to run DINOv2 or project the points again.

## Use the existing cache

### 1. Get the code

```bash
git clone --branch aligned-data-generation --single-branch \
  https://github.com/meltemsahinozkoc/pix2point.git pix2point-aligned
cd pix2point-aligned

# In your Python environment, with PyTorch/torchvision installed:
python -m pip install -e .
```

Python 3.10+ is required. The checked environment is Python 3.11, PyTorch 2.4.1, torchvision 0.19.1, and CUDA 12.4. Cache reading works on CPU; DINOv2 feature extraction normally uses a GPU.

Git contains the code and example configuration. Datasets, model weights, and generated caches are stored separately on NAS.

### 2. Locate the data

On the current project server:

```bash
export S3DIS_CACHE_ROOT=/home/nas3/user/wooseok/DB/S3DIS/pix2point-cache
export ALIGNED_INDEX=/home/nas/user/wooseokkim/DB/Stanford2D3DS/pix2point/area3-v1/index.json
```

| Path | Purpose |
|---|---|
| `$S3DIS_CACHE_ROOT/rooms/Area_3/<room>/` | Point cloud arrays and labels |
| `$S3DIS_CACHE_ROOT/split-seed0-val0p2.json` | Training/validation room split |
| `$ALIGNED_INDEX` | Room list, cache locations, verification status, and coverage |
| `area3-v1/verification.json`, next to the index | Summary of the completed Area 3 cache checks |

These paths require access to the server's NAS mounts. On another machine, copy the required room arrays and teacher caches to your shared storage and update the paths, including each entry's `root` in your copy of the index.

**Use the index to find each cache.** Most rooms are under `area3-v1/rooms/Area_3/`, but `office_10` reuses the earlier `area3-office10-v1` directory.

The completed cache, verified on October 23, 2026, contains:

| Item | Value |
|---|---:|
| Area 3 training rooms | 18 |
| Rooms with teacher caches | 16 |
| Registered RGB views processed | 2,516 |
| Training points | 13,242,838 |
| Points with valid teacher targets | 12,240,626 |
| Coverage across all 18 training rooms | 92.43% |

`Area_3/hallway_5` and `Area_3/storage_2` have no registered views and are marked `NO_REGISTERED_VIEWS` in the index. They can still be used for supervised training, but have no teacher targets for distillation.

The five held-out validation rooms are `hallway_4`, `hallway_6`, `lounge_1`, `lounge_2`, and `office_9`. They are excluded from this teacher cache.

### 3. Read point inputs and matching targets

Run this Python example after setting the two environment variables above:

```python
import json
import os
from pathlib import Path

import numpy as np
from aligned_data import AlignedTeacherCache

room_id = "Area_3/office_10"
index = json.loads(Path(os.environ["ALIGNED_INDEX"]).read_text())
entry = next(row for row in index["rooms"] if row["room_id"] == room_id)
assert entry["status"] == "VERIFIED"

room_dir = Path(os.environ["S3DIS_CACHE_ROOT"]) / "rooms" / room_id
cache = AlignedTeacherCache(entry["root"], room_cache=room_dir)

xyz = np.load(room_dir / "xyz.npy", mmap_mode="r")
rgb = np.load(room_dir / "rgb.npy", mmap_mode="r")
labels = np.load(room_dir / "labels.npy", mmap_mode="r")

# Example only: replace this with your block sampler's original point IDs.
point_ids = np.random.default_rng(0).choice(
    cache.num_points, size=1024, replace=False
)
point_xyz = xyz[point_ids]        # (1024, 3), raw metric coordinates
point_rgb = rgb[point_ids]        # (1024, 3), uint8 in [0, 255]
point_labels = labels[point_ids]  # (1024,), semantic class IDs
targets = cache.gather(point_ids)

print(targets["teacher_features"].shape)  # (1024, 384), float32
print(targets["valid_mask"].shape)        # (1024,), bool
print(targets["view_counts"].shape)       # (1024,), uint16
```

The arrays are memory-mapped, so you can read sampled points without loading the whole feature matrix into RAM. Create and reuse the cache reader per room; construction checks source hashes and should not happen for every training batch.

### 4. Connect your training loader

Your block sampler must return **original room point IDs** alongside its sampled XYZ and RGB. Pass those IDs to `cache.gather()`, then apply the same point order to the student inputs and teacher targets.

- Normalize or augment XYZ/RGB as needed for the student while retaining the original IDs.
- Sampling, shuffling, or repeating points is supported; `gather()` preserves the requested order and duplicates.
- Project the student features to 384 dimensions and compute the distillation loss only where `valid_mask` is true.
- If a batch has no valid targets, skip its distillation update.
- Points without teacher targets can still participate in supervised fine-tuning using their labels.

For one sampled block, a cosine-loss calculation looks like this:

```python
import torch
import torch.nn.functional as F

# student_features: your projected student output, shape (N, 384)
teacher = torch.as_tensor(
    targets["teacher_features"],
    device=student_features.device,
    dtype=student_features.dtype,
)
valid = torch.as_tensor(
    targets["valid_mask"], device=student_features.device
)
if valid.any():
    loss = (
        1 - F.cosine_similarity(student_features[valid], teacher[valid], dim=-1)
    ).mean()
    # Backpropagate through the student using this loss.
```

A point ID is a row index in the prepared room arrays. It is **not** an index in an arbitrary reordered point cloud or a separately loaded whole-room TXT file. The reader checks that the supplied room arrays match the source used to build the cache.

## Generate a cache

### Required inputs

| Input | What it provides |
|---|---|
| S3DIS `Area_3/<room>/Annotations/*.txt` | XYZ, per-point RGB, and semantic labels |
| Stanford2D3DS `area_3/data/rgb/` | Registered RGB images for DINOv2 |
| Stanford2D3DS `area_3/data/depth/` | Depth images for visibility checks |
| Stanford2D3DS `area_3/data/pose/` | Camera intrinsics and extrinsics |

XYZ comes from S3DIS. A Stanford2D3DS archive without separate XYZ files is sufficient when its registered RGB, depth, and pose files are present.

The following example creates a **new** output on NAS. Choose a fresh output directory when regenerating the shared cache.

```bash
export S3DIS_RAW=/home/nas3/user/wooseok/DB/S3DIS/Stanford3dDataset_v1.2
export STANFORD2D3DS_AREA3=/home/nas/user/wooseokkim/DB/Stanford2D3DS/raw/area_3
export TORCH_HUB_DIR=/home/nas/user/wooseokkim/DB/Stanford2D3DS/cache/torch_hub

export GENERATION_ROOT=/home/nas/user/wooseokkim/DB/Stanford2D3DS/pix2point/rebuild-example
export S3DIS_ROOM_CACHE="$GENERATION_ROOT/room_arrays/Area_3/office_10"
export ALIGNED_OUTPUT="$GENERATION_ROOT/teacher/Area_3/office_10"

# 1. Convert raw annotations into stable room arrays.
python -m aligned_data prepare --raw-root "$S3DIS_RAW" \
  --room-id Area_3/office_10 --room-cache "$S3DIS_ROOM_CACHE"

# 2. Compute point-to-pixel matches and visibility.
python -m aligned_data geometry --config configs/aligned_data/office10.json

# 3. Extract DINOv2 features and aggregate them into point targets.
python -m aligned_data features --config configs/aligned_data/office10.json

# 4. Check source identity, outputs, and feature aggregation.
python -m aligned_data verify --cache-root "$ALIGNED_OUTPUT" \
  --room-cache "$S3DIS_ROOM_CACHE"
```

Alternatively, `python -m aligned_data build --config configs/aligned_data/office10.json` runs steps 2 and 3 together.

The package does not download datasets. If the teacher weights are missing, feature extraction downloads the pinned DINOv2-S model into the configured NAS `torch_hub` directory.

### Configuration

The example [`configs/aligned_data/office10.json`](configs/aligned_data/office10.json) contains:

```json
{
  "room_id": "Area_3/office_10",
  "room_cache": "${S3DIS_ROOM_CACHE}",
  "registered_root": "${STANFORD2D3DS_AREA3}",
  "output_root": "${ALIGNED_OUTPUT}",
  "torch_hub": "${TORCH_HUB_DIR}",
  "device": "cuda:0",
  "image_size": 518,
  "depth_tolerance_m": 0.2
}
```

Copy this file and change `room_id` and the paths for another room. `room_cache` is the exact room directory; `registered_root` is the Area directory containing `data/`. Paths support environment variables and `~`; relative paths are resolved from the configuration file's directory.

Raw annotation preparation currently supports Area 3. Run the per-room commands for each required training room. The shared `index.json` is the manifest of the completed batch; the per-room CLI does not create an Area-wide index.

For split enforcement, add `"split_path": "${S3DIS_SPLIT}"` to your configuration and export the split file path. The room must belong to the training list and be absent from validation/test lists.

Completed compatible stages can be reused. Partial or conflicting outputs are rejected. The existing shared cache can be read directly; to regenerate it with this package, use a fresh `output_root`, because the earlier cache layout lacks the package's `geometry.json` stage manifest.

## What each stage computes

| Stage | Operation | Output |
|---|---|---|
| Room preparation | Sort annotation files by class name and numeric instance number; preserve rows within each file | Stable room arrays and point IDs |
| Geometry | Project raw XYZ through the registered camera matrices; check camera depth, image bounds, and depth agreement | Visible point IDs and pixel coordinates per view |
| Teacher extraction | Run frozen `dinov2_vits14` on RGB resized to 518 × 518 with ImageNet normalization | A 384 × 37 × 37 feature map per view |
| Aggregation | Bilinearly sample each visible point's image features, average its valid views, then L2-normalize | A 384-dimensional teacher target per matched point |
| Verification | Check hashes, point identity, counts, feature norms, and an independent aggregation calculation | Verification report |

Depth PNG values are divided by 512 to obtain meters. Values 0 and 65535 are invalid, and the default depth tolerance is 0.2 m. Raw XYZ is projected without a room-angle rotation.

DINOv2 runs in evaluation mode with frozen weights. Aggregation uses float32; final targets are stored as float16 and returned by `gather()` as float32.

## Files you will use

### Room arrays

```text
<room_cache>/
├── xyz.npy          # (N, 3), float64, raw XYZ in meters
├── rgb.npy          # (N, 3), uint8
├── labels.npy       # (N,), int64, semantic class IDs
├── instance.npy     # (N,), int32, annotation object IDs
└── metadata.json    # Source files, row ordering, class names, hashes
```

### Teacher cache

| File | Contents | Needed during distillation? |
|---|---|---|
| `teacher_features.npy` | Float16 array of shape `(N, 384)` | Yes |
| `valid_mask.npy` | Boolean array of shape `(N,)`; true when a target exists | Yes |
| `view_counts.npy` | Uint16 array of shape `(N,)`; contributing views per point | Loaded by the reader |
| `point_ids.npy` | Int32 original row IDs, `0 … N-1` | Loaded by the reader |
| `metadata.json` | Room identity, teacher settings, source/output hashes | Yes |
| `geometry/*.npz` | Point-to-pixel matches, camera depth, depth residuals | For inspection or regeneration |
| `feature_maps/*.npy` | Float32 DINOv2 feature maps per view | For inspection or regeneration |
| `views.json` | Processed view list and file information | For inspection or verification |
| `verification.json` | Cache verification results | For checking the completed output |
| `geometry.json` | Geometry stage manifest written by this package | For stage reuse |

Invalid points retain zero teacher features and `valid_mask=False`. Keep the five reader files together with the matching room arrays when sharing a cache for training. Keep the complete cache if you also want to run full verification or regenerate targets.

## Code layout

| File or directory | Responsibility |
|---|---|
| [`src/aligned_data/__main__.py`](src/aligned_data/__main__.py) | CLI commands |
| [`rooms.py`](src/aligned_data/rooms.py) | Raw annotation loading and stable point ordering |
| [`geometry.py`](src/aligned_data/geometry.py) | Camera projection and visibility checks |
| [`teacher.py`](src/aligned_data/teacher.py) | Frozen DINOv2 loading, image preprocessing, and feature sampling |
| [`pipeline.py`](src/aligned_data/pipeline.py) | Per-room geometry and feature-generation stages |
| [`cache.py`](src/aligned_data/cache.py) | Memory-mapped cache reader and optional sparse NPZ export |
| [`config.py`](src/aligned_data/config.py) | Configuration defaults and path validation |
| [`verify.py`](src/aligned_data/verify.py) | Cache integrity and alignment checks |
| [`_vendor/ditr/`](src/aligned_data/_vendor/ditr) | Preserved upstream source, LICENSE, and source hashes |
| [`configs/aligned_data/`](configs/aligned_data) | Example per-room configuration |
| [`tests/`](tests) | Geometry, point identity, cache, teacher, and CLI tests |

The dense cache reader is the main interface. `export-targets` is also available if a separate loader specifically requires sparse NPZ targets; no export is needed for `AlignedTeacherCache`.

For more implementation detail, see [the preprocessing guide](docs/aligned_data_generation.md).

## Upstream source and checks

The required original DINO in the Room files are preserved unchanged under [`src/aligned_data/_vendor/ditr/`](src/aligned_data/_vendor/ditr), including the original [LICENSE](src/aligned_data/_vendor/ditr/LICENSE) and [source manifest](src/aligned_data/_vendor/ditr/SOURCES.json). The geometry wrapper uses the preserved `points2image` helper.

- DINO in the Room revision: `f66d1dadb82e97ded7750567a043e4783305b01c`.
- Official DINOv2 revision: `7764ea0f912e53c92e82eb78a2a1631e92725fc8`.
- Teacher model: `dinov2_vits14` (DINOv2-S, 384-dimensional features).

To run the package tests while keeping temporary arrays on NAS:

```bash
export TMPDIR=/home/nas/user/wooseokkim/DB/Stanford2D3DS/tmp/aligned-data-tests
mkdir -p "$TMPDIR"
python -m unittest discover -s tests -v
```
