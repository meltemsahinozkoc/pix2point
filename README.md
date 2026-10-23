# Aligned data generation

Create **DINOv2-S teacher features for S3DIS points in Area 3**. During distillation, the student reads XYZ + RGB and the matching cached teacher targets.

## 1. Required data and environment

Use Linux, Python 3.10+, and [PyTorch with torchvision](https://pytorch.org/get-started/locally/) installed for your CUDA environment. A CUDA GPU is recommended for feature extraction.

| Download | Files to keep |
|---|---|
| [S3DIS v1.2 — ETH mirror](https://cvg-data.inf.ethz.ch/s3dis/): `Stanford3dDataset_v1.2.zip` | All 23 `Area_3/*/Annotations/` directories |
| [Stanford2D3DS — Redivis](https://sdss.redivis.com/datasets/f304-a3vhsvcaf): `area_3_no_xyz.tar` in `no_xyz` | The complete Area 3 `rgb`, `depth`, and `pose` directories |

Redivis may require sign-in and dataset access approval. The `no_xyz` archive is sufficient: **XYZ comes from S3DIS**. Other Areas are not needed.

Download and extract the files yourself, then arrange them as follows. Replace `/path/to/your/DB` with your storage directory.

```text
/path/to/your/DB/
├── S3DIS/Stanford3dDataset_v1.2/Area_3/
│   ├── office_10/Annotations/*.txt
│   └── ... (all 23 rooms)
└── Stanford2D3DS/area_3/data/
    ├── rgb/
    ├── depth/
    └── pose/
```

The same room name refers to the same physical room in both datasets. For example, `office_10` is one room in Area 3.

## 2. Set up the package and DINOv2-S

```bash
git clone --branch aligned-data-generation --single-branch \
  https://github.com/meltemsahinozkoc/pix2point.git pix2point-aligned
cd pix2point-aligned

export DB_ROOT=/path/to/your/DB
export PYTHON=python3  # Python executable in your chosen environment
bash scripts/setup_aligned_data.sh "$DB_ROOT"
```

This installs the package using [`pyproject.toml`](pyproject.toml), downloads the pinned official [DINOv2-S](https://github.com/facebookresearch/dinov2) (`dinov2_vits14`), and checks it with a CPU forward pass. Weights are stored in `$DB_ROOT/torch_hub/checkpoints/`; the setup report is `$DB_ROOT/torch_hub/setup.json`. First setup needs internet access. Later runs reuse the downloaded model.

## 3. Generate Area 3 aligned data

```bash
bash scripts/generate_area3.sh "$DB_ROOT" --device cuda:0
```

The script checks the complete **23-room / 3,704-image** input, then processes rooms on the selected GPU:

1. **Prepare point IDs:** save S3DIS XYZ, RGB, and labels in a fixed row order. Each row number is its point ID.
2. **Calculate geometry:** project raw XYZ into each camera image and check depth to find visible point–pixel matches.
3. **Extract DINOv2 feature maps:** run frozen DINOv2-S on each RGB image, producing a `384 × 37 × 37` spatial feature map.
4. **Align and save targets:** sample that map at each matched pixel, average across visible views, and L2-normalize. Each matched point gets a 384-dimensional teacher target.
5. **Verify the results:** check point IDs, source files, saved arrays, and feature aggregation before recording completion.

Geometry runs on CPU, so GPU usage can be low during that stage.

Outputs:

| Path under `$DB_ROOT` | Contents |
|---|---|
| `pix2point/room_arrays/Area_3/<room>/` | `xyz.npy`, `rgb.npy`, `labels.npy`, `instance.npy`, source metadata |
| `pix2point/teacher/Area_3/<room>/` | Teacher targets, validity mask, view counts, geometry, feature maps |
| `pix2point/teacher/Area_3/index.json` | Every room's status, paths, counts, and verification hashes |

The current pipeline prepares point arrays for **all 23 rooms** and creates **21 teacher caches**. It skips `hallway_5` and `storage_2` with status `NO_REGISTERED_VIEWS` because of the image-selection limitation below. Cache generation includes validation rooms; your training code chooses the split.

Rerun the same command to reuse completed compatible rooms. Missing input files or partial/conflicting cache files produce an error; the script does not delete them. The complete index records verified caches and the two skipped rooms.

### Why two rooms are skipped

An image's room name identifies **where the camera is**, as defined in the [Stanford2D3DS README](https://github.com/alexsax/2D-3D-Semantics#2d-modalities). The image can also show a neighboring room. We verified these examples using projection, depth, and semantic labels:

- `hallway_5` is visible in images named `lounge_1`.
- `storage_2` is visible in images named `conferenceRoom_1`.

The current [image-selection code](src/aligned_data/pipeline.py) only accepts images whose room name matches the point-cloud room. It therefore skips these two rooms before checking geometry. **`NO_REGISTERED_VIEWS` does not mean that no usable images exist.** Supporting these rooms requires selecting images from other rooms in the same Area and checking their projection and depth visibility; this is not implemented yet.

The missing `Area_3/hallway_5` images were also reported in [upstream issue #44](https://github.com/alexsax/2D-3D-Semantics/issues/44). Our archive matches the [official MD5 checksum](https://github.com/alexsax/2D-3D-Semantics/wiki/Checksum-Values-for-Data), and the extracted RGB/depth/pose filename lists match the archive. The original archive also contains no files named for these two rooms.

## Read targets during training

```python
import json
import os
from pathlib import Path

import numpy as np
from aligned_data import AlignedTeacherCache

db = Path(os.environ["DB_ROOT"])
index = json.loads((db / "pix2point/teacher/Area_3/index.json").read_text())
room = next(r for r in index["rooms"] if r["room_id"] == "Area_3/office_10")
room_dir = Path(room["room_cache"])
cache = AlignedTeacherCache(room["root"], room_cache=room_dir)

point_ids = np.arange(1024)  # replace with your sampler's original room row IDs
xyz = np.load(room_dir / "xyz.npy", mmap_mode="r")[point_ids]
rgb = np.load(room_dir / "rgb.npy", mmap_mode="r")[point_ids]
targets = cache.gather(point_ids)
teacher_features = targets["teacher_features"]  # (1024, 384), float32
valid_mask = targets["valid_mask"]              # (1024,), bool
```

Create one reader per room and keep **the same point IDs** for student inputs and teacher targets. Compute distillation loss only where `valid_mask` is true; skip updates with no valid targets. DINOv2 and geometry calculation are already finished at this point.

## Code layout

- [`batch.py`](src/aligned_data/batch.py): all-Area3 preparation, generation, and verification.
- [`rooms.py`](src/aligned_data/rooms.py) / [`geometry.py`](src/aligned_data/geometry.py): stable point rows and visible pixel matches.
- [`teacher.py`](src/aligned_data/teacher.py) / [`pipeline.py`](src/aligned_data/pipeline.py): feature maps and per-point targets.
- [`cache.py`](src/aligned_data/cache.py) / [`verify.py`](src/aligned_data/verify.py): target reading and verification.
- [`_vendor/ditr/`](src/aligned_data/_vendor/ditr): preserved DINO in the Room source and LICENSE.

See the [detailed guide](docs/aligned_data_generation.md) for file shapes, preprocessing details, and sharing existing caches. Data and model weights are stored outside Git.
