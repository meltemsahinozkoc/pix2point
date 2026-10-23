# Aligned data details

Follow the [README](../README.md) for dataset downloads, folder layout, DINOv2-S setup, and the two shell commands that process all Area 3 rooms.

## Geometry and feature alignment

1. `rooms.py` reads S3DIS annotation files in class-name and numeric-instance order, preserving rows within each file. A point ID is the row index in these prepared arrays, not an index from a separately loaded whole-room TXT file.
2. `geometry.py` projects raw metric XYZ with `camera_rt_matrix` and `camera_k_matrix`. A match must have positive camera depth, fall inside the image, and agree with registered depth within 0.2 m. Depth PNG values are divided by 512; values 0 and 65535 are invalid.
3. `teacher.py` resizes RGB to 518 × 518 with bicubic interpolation and ImageNet normalization. Frozen `dinov2_vits14` produces a 384 × 37 × 37 feature map.
4. `pipeline.py` bilinearly samples the map at each visible point's pixel position, averages features across its visible views, and L2-normalizes the average. Final targets use float16 storage.

Raw XYZ is used for geometry without room-angle correction or model-input normalization. DINOv2 supplies image features; camera parameters and depth supply the correspondence.

For feature sampling, pixel centers map to normalized coordinates as `2 * (uv + 0.5) / (width, height) - 1`, with `align_corners=False` and border padding.

## Output files

For a room with N points:

| File | Contents |
|---|---|
| `teacher_features.npy` | N × 384 float16 targets |
| `valid_mask.npy` | N boolean flags |
| `view_counts.npy` | N uint16 observation counts |
| `point_ids.npy` | N original row IDs, int32 |
| `geometry/*.npz` | Visible point IDs, pixel coordinates, camera depth, depth residual |
| `feature_maps/*.npy` | 384 × 37 × 37 float32 map per image |
| `metadata.json`, `views.json`, `geometry.json` | Source identity, model/config settings, view lists, hashes |
| `verification.json` | Source, array, norm, and independent aggregation checks |

Source room arrays contain `xyz.npy` (float64), `rgb.npy` (uint8), `labels.npy` (int64), `instance.npy` (int32), and `metadata.json`.

`AlignedTeacherCache` memory-maps the targets and returns float32 features for requested IDs. It preserves the requested order and duplicates. Unmatched points have zero targets and `valid_mask=False`; they remain usable for supervised training.

The all-Area3 index includes all 23 rooms. Each `VERIFIED` entry identifies the source arrays and teacher cache; `NO_REGISTERED_VIEWS` identifies `hallway_5` and `storage_2`. All rooms are prepared independently of the training split.

## Single-room commands and custom paths

Use these commands for a subset or a storage layout different from the all-Area3 default:

```bash
export DB_ROOT=/path/to/your/DB
export PYTHON=python3  # use the same environment as setup
export S3DIS_RAW="$DB_ROOT/S3DIS/Stanford3dDataset_v1.2"
export STANFORD2D3DS_AREA3="$DB_ROOT/Stanford2D3DS/area_3"
export S3DIS_ROOM_CACHE="$DB_ROOT/pix2point/room_arrays/Area_3/office_10"
export ALIGNED_OUTPUT="$DB_ROOT/pix2point/teacher/Area_3/office_10"
export TORCH_HUB_DIR="$DB_ROOT/torch_hub"

"$PYTHON" -m aligned_data prepare --raw-root "$S3DIS_RAW" \
  --room-id Area_3/office_10 --room-cache "$S3DIS_ROOM_CACHE"
"$PYTHON" -m aligned_data build --config configs/aligned_data/office10.json
"$PYTHON" -m aligned_data verify --cache-root "$ALIGNED_OUTPUT" \
  --room-cache "$S3DIS_ROOM_CACHE"
```

Copy [the config](../configs/aligned_data/office10.json) and change `room_id` and paths for another room. Paths expand environment variables and `~`; relative paths use the config directory. Set `device` in the config to select a GPU. If you explicitly supply `split_path`, the room must belong to its training pool and be absent from validation/test.

To separate the two expensive stages:

```bash
"$PYTHON" -m aligned_data geometry --config configs/aligned_data/office10.json
"$PYTHON" -m aligned_data features --config configs/aligned_data/office10.json
```

Raw annotation preparation currently supports Area 3.

## Reruns and sharing

The all-Area3 command checks complete inputs before generating outputs. It accepts completed compatible stages and rejects source/config mismatches or unfinished artifacts without deleting them. Existing verification reports are preserved on a successful reuse. A second batch using the same output directory is rejected while one is running. Only a fully verified batch replaces `index.json`.

For training on another server, share these together:

- Teacher cache: `teacher_features.npy`, `valid_mask.npy`, `view_counts.npy`, `point_ids.npy`, and `metadata.json`.
- Matching source room: `xyz.npy`, `rgb.npy`, `labels.npy`, `instance.npy`, and `metadata.json`.

Pass the copied room/cache paths to `AlignedTeacherCache`; index paths refer to the machine that generated them. Training needs neither RGB images nor DINOv2 weights once it has these files. Keep `geometry/`, `feature_maps/`, view manifests and verification reports if you also want full verification or inspection. Large cache files should be distributed separately from ordinary Git commits.

## Model and upstream source

Setup uses the official DINOv2 repository pinned to `7764ea0f912e53c92e82eb78a2a1631e92725fc8`, model `dinov2_vits14`. It saves code and weights under `$DB_ROOT/torch_hub`, validates a frozen model in eval mode on CPU, and records checkpoint SHA256 in `setup.json`. Feature generation uses the same loader and weights on the selected device.

Original [DINO in the Room](https://github.com/RWTHVision/ditr) files at `f66d1dadb82e97ded7750567a043e4783305b01c` are preserved under `src/aligned_data/_vendor/ditr`, with LICENSE and SHA256 manifest. The geometry wrapper calls the preserved `points2image` helper.

The checked environment is Python 3.11, PyTorch 2.4.1, torchvision 0.19.1, and CUDA 12.4.

## Package checks

```bash
export TMPDIR="$DB_ROOT/tmp/aligned-data-tests"
mkdir -p "$TMPDIR"
"$PYTHON" -m unittest discover -s tests -v
```

Tests cover geometry/depth visibility, image-edge rounding, annotation ordering, source identity, sampling/aggregation, the CLI, full-Area3 input checks, reuse/failure behavior, and portable shell setup.
