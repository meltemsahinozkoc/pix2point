# Official DINO in the Room baseline

The [official DITR repository](https://github.com/RWTHVision/ditr) is public. It uses **PTv3**. Our earlier DGCNN scratch pilot is a separate experiment, not a reproduction of the paper.

The first official-code baseline uses the authors' **D-DITR pretrained checkpoint**, then fine-tunes it on S3DIS. This reuses the authors' distillation pretraining. It does not train a new DINOv2 teacher or rerun distillation.

## Current status

As of **2026-10-23 04:56 KST**, environment installation, checkpoint loading, real-data forward/backward, large-room inference, and a 17-iteration three-GPU run have passed. The full D-DITR fine-tuning run started at **04:52 KST**, from the original pretrained checkpoint with a fresh head and optimizer. It is still running; **no new baseline mIoU has been verified**.

[Readiness evidence](results/2026-10-23/ditr_readiness.json) records the checks and the launch snapshot. It is not a live status file or a benchmark result. The measured checks include a training batch of 819,200 points and a 1,323,442-point test fragment.

Training outputs are in `/home/nas3/user/wooseok/DB/DITR/runs/s3dis-dditr-ft-seed0`. After training and the official final evaluation finish successfully, a deterministic continuation checks checkpoints/logs and recomputes the confusion matrix over all 68 Area 5 predictions (78,719,063 points), then writes `VERIFIED_REPORT.md` there. It rejects incomplete or inconsistent results. The supervision window is 24 hours from launch; there is no automatic chat notification.

The short distributed check averaged about 2.6 seconds per iteration after startup. This suggests roughly four hours of training, plus validation and final TTA; it is an estimate, not a completion deadline.

## What is public

| Model | Available artifact | What we still need to run |
|---|---|---|
| DITR with image injection | S3DIS checkpoint; README reports 74.1 mIoU | Registered 2D images and image-to-point preprocessing |
| D-DITR pretraining | ScanNet and ScanNet+Structured3D checkpoints | S3DIS supervised fine-tuning |
| D-DITR fine-tuned on S3DIS | README reports 75.0; checkpoint still marked uploading | Run our own fine-tuning and evaluation |

The numbers above are **authors' published references**, not our measurements. Inventory checked at Hugging Face revision `a656b4385aa28060b30152676023903a923b4a17`.

## Exact assets

- Code: `RWTHVision/ditr`, commit `f66d1dadb82e97ded7750567a043e4783305b01c`, separate sibling checkout `../ditr`.
- Weights: [ScanNet+Structured3D distilled model](https://huggingface.co/rwthvision/ditr/tree/main/scannet200/distill-ptv3_scannet200%2Bstructured3d_dino-L), `model/model_last.pth`.
- Dataset: [Pointcept/s3dis-compressed](https://huggingface.co/datasets/Pointcept/s3dis-compressed), revision `3f489a06508a316b4ee4e0e8d4ec6c740e460430`. The [Pointcept README linked by DITR](https://github.com/Pointcept/Pointcept/blob/c4363c86e1e77325645d44bc8052b338031f1b30/README.md#s3dis) explicitly provides this mirror with normals and aligned coordinates.
- All downloaded datasets, processed arrays, and checkpoints are under `/home/nas3/user/wooseok/DB/DITR`. The earlier raw S3DIS and pix2point cache remain unchanged.

| File | Bytes | SHA256 |
|---|---:|---|
| Distilled checkpoint |556124608|`e285c93299f2b88c47913bc6d419fccf6146a3a81edd39f8f37cd1441f2b358d`|
| S3DIS archive |2036646854|`ecddae85c5d0a53606d47c4859821e790072dfb771a3f0044eb958056eb71b1d`|

## Why a different dataset cache is needed

PTv3 receives XYZ as `coord`, and **RGB+normal** as six input features. Our DGCNN uses XYZ+RGB as six channels. Matching channel counts does not make the inputs interchangeable.

The Pointcept arrays are `coord.npy`, `color.npy`, `normal.npy`, `segment.npy`, and `instance.npy`. Colors start as uint8 and are normalized to [-1, 1]. The mirror avoids reconstructing normals from the much larger Stanford2D3DS meshes. It does not include the registered images needed for DITR image injection or new distillation training.

## Training and evaluation

| Setting | D-DITR fine-tuning | PTv3 scratch reference |
|---|---|---|
| Config |[s3dis-dditr-finetune.py](../configs_exp/ditr-baseline/s3dis-dditr-finetune.py)|[s3dis-ptv3-scratch.py](../configs_exp/ditr-baseline/s3dis-ptv3-scratch.py)|
| Initialization |Official distilled backbone; new 13-class head|Random|
| Training data |Areas 1, 2, 3, 4, 6; 204 rooms|Same|
| Evaluation |Area 5; 68 rooms|Same|
| Dataset passes |300|3000|
| Evaluation cycles |30|100|
| Total batch size |12|12|
| Input |RGB+normal, separate XYZ|Same|
| Seed |0|0|

The released distilled checkpoint uses **PDNorm**, unlike the repository's plain base config. The fine-tuning overlay therefore inherits `semseg-pt-v3m1-0-ppt-ft.py`, which exactly matches the released backbone. Keep `condition="ScanNet"` in train/val/test: it selects the pretrained normalization branch; it does not change the S3DIS labels or split.

A correct load has all 880 backbone entries matched, only `seg_head.weight/bias` missing, and only `proj.weight/bias` unexpected. The official training loader uses `strict=False`, so this compatibility check must be explicit. The raw distillation checkpoint has no S3DIS semantic head and cannot directly produce a valid segmentation score.

The full fine-tuning schedule has 5,100 training iterations with 204 rooms and batch 12. Upstream `epoch=300` is implemented as 30 evaluation cycles with 10 dataset repeats each. Final `PreciseEvaluator` evaluates the validation-best checkpoint with 10 test augmentations. Report its score separately from rolling validation. With three GPUs, the upstream validation sampler pads 68 rooms to 69 entries, so one room contributes twice to rolling validation and checkpoint selection. The final tester deduplicates by room name. Our independent final check recomputes metrics from exactly 68 saved predictions. This is a documented execution difference, not an exact reproduction claim.

The previous DGCNN report uses a 42-room validation split inside the training Areas. Its mIoU is not directly comparable to this Area 5 protocol. One seed is a baseline, not evidence of statistical significance. To isolate the benefit of initialization, a separate control must also match architecture and training budget.

## Run commands

The official code and Python environment are separate from the team's existing DGCNN environment. The commands below reproduce the verified setup. A run is already active in the named output directory; use a new output directory for an additional run.

```bash
cd /home/wooseok/project/IDL_Proj/ditr
export PYTHONPATH=.
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export XDG_CACHE_HOME=/home/nas3/user/wooseok/DB/DITR/cache
export TORCH_HOME=/home/nas3/user/wooseok/DB/DITR/cache/torch
export HF_HOME=/home/nas3/user/wooseok/DB/DITR/cache/huggingface
export TMPDIR=/dev/shm/ditr-wooseok-runtime
mkdir -p "$TMPDIR"
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1 PYTHONDONTWRITEBYTECODE=1

# Recheck GPU availability first. Full run starts from a fresh checkpoint/state.
CUDA_VISIBLE_DEVICES=0,2,3 .venv311/bin/python tools/train.py \
  --config-file ../pix2point/configs_exp/ditr-baseline/s3dis-dditr-finetune.py \
  --num-gpus 3
```

Scratch uses the second config and its own output directory; it is substantially longer. Full training must follow a successful real-data forward/backward and capacity check. Use only available GPUs. Three GPUs with four samples each retain total batch 12, but change local BatchNorm grouping relative to four GPUs with three samples each. No DITR benchmark score should be reported from a smoke test.

## Environment provenance

The isolated environment is `../ditr/.venv311`, using managed Python 3.11.14 and the unchanged official `uv.lock`. Package downloads and build cache are on NAS. The existing pix2point environment is unchanged.

The lock specifies PyTorch 2.4.1 with CUDA 12.4, FlashAttention 2.6.3, and spconv-cu120 2.3.6. Local CUDA extensions use the installed CUDA 12.6 toolkit. This toolkit difference and the GPU allocation must be reported alongside measured results. Installation completed successfully. Imports of PyTorch, FlashAttention, spconv, pointops, and Pointcept passed. Both config overlays load, and the fine-tuning model, optimizer, scheduler, and transforms match the official config. GPU capacity and the three-GPU training/shutdown check passed.

Runtime IPC temporary files use `/dev/shm` (RAM) to avoid NFS multiprocessing cleanup errors. Dataset arrays, downloaded weights, training checkpoints, predictions, and logs remain on NAS.

For a fresh checkout on this RTX 4090 server, the installation used:

```bash
# Run from IDL_Proj; the existing sibling checkout is already prepared.
git clone https://github.com/RWTHVision/ditr.git ditr
git -C ditr checkout f66d1dadb82e97ded7750567a043e4783305b01c
cd ditr
export UV_CACHE_DIR=/home/nas3/user/wooseok/DB/DITR/cache/uv
export UV_PYTHON_INSTALL_DIR=/home/nas3/user/wooseok/DB/DITR/cache/python
export TMPDIR=/home/nas3/user/wooseok/DB/DITR/tmp
export CUDA_HOME=/usr/local/cuda-12.6
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=4
export UV_HTTP_TIMEOUT=300 UV_CONCURRENT_DOWNLOADS=4 UV_LINK_MODE=hardlink
uv python install 3.11.14
UV_PROJECT_ENVIRONMENT=.venv311 uv sync --frozen \
  --python "$UV_PYTHON_INSTALL_DIR/cpython-3.11.14-linux-x86_64-gnu/bin/python3.11"
```

Use the runtime environment variables in the training command above after installation. In particular, build temporary files use NAS, whereas multiprocessing IPC uses RAM. The official source is AGPL-3.0; our overlays keep its model and trainer unchanged.
