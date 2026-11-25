# Historical four-arm experiments with the common S3DIS split

The [current course experiment](surface-normal-finetuning.md) compares two supervised fine-tuning arms from the published shared DGCNN encoder. It reserves Area 5 for final evaluation. The four-arm pretraining commands and checkpoint selection below document the superseded November 18 design.

The final DINO/geometry study now consumes the shared protocol from main commit `9657eefc5915352d5476cdc20ef0ca28a6652594`, including the integrated source preparation and optimized teacher-cache generation. Generate one manifest for each label budget and use the same file across all conditions and training seeds. The removed private Area-5 and Area-3-pilot manifests are no longer runtime inputs.

For Area 5, the shared protocol fixes 204 training-pool rooms and all 68 Area-5 rooms for selection and reporting. Labels25 selects 51 rooms by the common stable hash ranking with subset seed 0; labels100 selects all 204. This replaces the former shuffle with seed 1729. `distill_train` contains exactly the training rooms with verified teacher targets; every excluded room has an explicit `NO_REGISTERED_VIEWS` record. DINO-only, geometry-only and combined pretraining use that same room list. Labeled training membership is independent of teacher availability.

Source metadata, point counts, source-array hashes, teacher index and teacher policy are sealed into the generated manifest and checked before use. Treat a changed source/cache inventory as a new experiment. Old private-protocol checkpoints cannot be resumed into this study.

## Fresh AWS checkout and runtime

This branch includes the adapter, study config, canonical preparation and tests. The handoff commit is local. On the source host, record the exact SHA and create a Git bundle outside the checkout. Transfer the bundle and SHA through your approved channel. Use the supplied SHA for the verification below.

```bash
git rev-parse mso/final
git bundle create /path/to/pix2point-final.bundle refs/heads/mso/final
# On the target Linux host
git clone --branch mso/final /path/to/pix2point-final.bundle pix2point
cd pix2point
test "$(git rev-parse HEAD)" = "${EXPECTED_FINAL_SHA:?set to the handoff SHA}"
PYTHONPATH="$PWD/src" python3 -m ditr_dgcnn.comparison --dry-run
```

The preview prints all child argument lists and unresolved inputs without loading Torch. A remote clone or pull reaches the published branch tip only. Git restores neither the workstation environment nor the untracked data, target caches, generated manifests, tracking receipts or model weights.

For a clean build use an x86-64 Linux CUDA 12.4 **development** image, compatible NVIDIA driver, Python 3.11 with venv, Git, GCC/G++ compatible with CUDA 12.4 (12 was used locally), and sufficient disk/RAM for extension builds. Set `CUDA_HOME` to the toolkit root and `TORCH_CUDA_ARCH_LIST` for the actual target GPU before compiling. Choose a fresh persistent software directory.

```bash
set -eu
: "${SOFTWARE_ROOT:?absolute persistent software directory}" "${CUDA_HOME:?}" "${TORCH_CUDA_ARCH_LIST:?}"
export PATH="$CUDA_HOME/bin:$PATH" CUDAHOSTCXX="${CXX:-g++}"
nvcc --version
mkdir -p "$SOFTWARE_ROOT"
python3.11 -m venv "$SOFTWARE_ROOT/uv-tools"
"$SOFTWARE_ROOT/uv-tools/bin/pip" install uv==0.9.5
uv="$SOFTWARE_ROOT/uv-tools/bin/uv"
export DITR_ROOT="$SOFTWARE_ROOT/ditr" UV_PROJECT_ENVIRONMENT="$SOFTWARE_ROOT/train"
git clone https://github.com/RWTHVision/ditr.git "$DITR_ROOT"
git -C "$DITR_ROOT" checkout --detach f66d1dadb82e97ded7750567a043e4783305b01c
echo "75d4b7d2a08e8b58aeaec75aedb0393273723dba54fa27377a5f4b3560356810  $DITR_ROOT/uv.lock" | sha256sum -c -
export MAX_JOBS=1 NVCC_THREADS=1
"$uv" sync --locked --project "$DITR_ROOT" --python "$(command -v python3.11)"
export PYTHON="$UV_PROJECT_ENVIRONMENT/bin/python"
"$uv" pip install --python "$PYTHON" -r configs/final/runtime-extras.txt
"$uv" pip check --python "$PYTHON"
export PYTHONPATH="$PWD/src:$DITR_ROOT" NO_ALBUMENTATIONS_UPDATE=1
CUDA_VISIBLE_DEVICES= WANDB_MODE=offline "$PYTHON" -m ditr_dgcnn.comparison --runtime-only
```

The extra pins supply the widget dependency of the upstream Open3D installation. The locally checked environment has 156 compatible packages. The runtime check imports the production trainer, datasets and native extensions and verifies the DITR commit, clean tracked upstream files, Python 3.11, Torch 2.4.1+cu124, CUDA build 12.4 and W&B 0.18.5. Official preflight additionally requires a visible CUDA device. Installation from the network and AWS hardware compatibility require execution on the target host.

## Required inputs and relocation

| Input | Files and evidence |
|---|---|
| Prepared S3DIS | All 272 `Area_N/room` directories under `S3DIS_CACHE_ROOT` or its `rooms/` child. Each contains `xyz.npy`, `rgb.npy`, `labels.npy`, `instance.npy` and `metadata.json` with original row identity and array SHA256s. |
| Frozen DINO targets | Complete schema-1 `ALIGNED_INDEX` covering all 272 rooms. Each verified row resolves to `metadata.json`, `verification.json`, `views.json`, `teacher_features.npy`, `valid_mask.npy`, `view_counts.npy` and `point_ids.npy`. Retain the original receipt bytes. Train-scoped indexes explicitly mark Area 5 unrequested. |
| Shared split | Generated v2 `S3DIS_SPLIT` with test area 5, label percent 25 and subset seed 0. All three pretrained arms use every eligible training room. Exclusions come only from verified index evidence of zero registered views. |
| PCA targets | Under `GEOMETRY_ROOT/Area_N/room` for each eligible room, retain `metadata.json`, `normals.npy`, `valid.npy`, `reason.npy` and `point_ids.npy`. These can be rebuilt from the exact source XYZ and verified split. |
| Runtime/output | Pinned DITR source and interpreter, a fresh absolute `FINAL_OUTPUT_ROOT` on writable persistent storage, an authenticated account with access to the confirmed W&B destination. Each phase reserves a new output directory. |

**Restore prepared assets.** Obtain them from a trusted producer or independently authenticated release. Copy directories byte-for-byte. Relative teacher roots resolve against the index directory. For absolute roots, mount the same directory layout on AWS and verify that the files resolve. The raw index SHA binds its path strings. Preserve the original index. If its paths cannot resolve, generate a **new** index in a fresh location using the canonical preparation and generate a fresh validated manifest against it. Keep old outputs together under their original provenance. A different index digest prevents checkpoint resume or transfer across that change.

**Rebuild from raw assets.** Use the original unaligned-coordinate S3DIS `Stanford3dDataset_v1.2/Area_*/<room>/Annotations/*.txt` and registered Stanford2D3DS `area_1, area_2, area_3, area_4, area_5a, area_5b, area_6`. Each registered subtree needs paired `data/rgb/*_domain_rgb.png`, `data/depth/*_domain_depth.png` and `data/pose/*_domain_pose.json`. Teacher generation needs pinned DINOv2 source `7764ea0f912e53c92e82eb78a2a1631e92725fc8` and `dinov2_vits14_pretrain.pth` in the configured Torch Hub cache, or authorized download during setup. Existing validated dense targets can be used without loading teacher weights. [Dataset access and directory layout](../README.md#1-install-the-data)

Copy `configs/cached_dgcnn/full_s3dis.env.example` to ignored `pipeline.env`. Set actual `DB_ROOT`, raw/registered paths, the pinned `DITR_ROOT`, `TRAIN_PYTHON` and `PREP_PYTHON`. Set `LABEL_PERCENT=25`, `TEST_AREA=5`, `SUBSET_SEED=0`, `SEED=0`, and keep the canonical `CACHE_AREAS=train` preset for new preparation. Complete all-area caches are also supported with their original identities. Preview these stages individually, then execute each needed stage on authorized compute by dropping `--dry-run`.

```bash
for stage in prepare cache split; do
  bash scripts/run_cached_pipeline.sh "$stage" --config pipeline.env --dry-run
done
```

Set the matching absolute paths in an ignored copy of `configs/final/local.env.example`, then source it. For restored assets the following sequence creates the labels25 manifest or checks that the existing file matches the entire rederived protocol.

```bash
mkdir -p _mso
test -e _mso/final.env || cp configs/final/local.env.example _mso/final.env
# Fill in the actual persistent paths before sourcing.
source _mso/final.env
"$PYTHON" -m ditr_dgcnn.protocol create --test-area 5 --label-percent 25 --subset-seed 0 \
  --source-root "$S3DIS_CACHE_ROOT" --teacher-index "$ALIGNED_INDEX" --output "$S3DIS_SPLIT"
"$PYTHON" -m ditr_dgcnn.final prepare-geometry --dry-run
# If normal targets need to be built on the execution host:
"$PYTHON" -m ditr_dgcnn.final prepare-geometry --execute
```

**Cohort integrity.** The audit at `38e7169` reproduced a verified room being falsely moved into no-view exclusions. Structural validation accepted the smaller pool. Current final preflight rederives the whole manifest from the trusted source/index; dataset loading also binds the validated bytes. DINO loaders compare both membership partitions to the index. The separate audit worktree remains independent.

**Independent seal option.** An operator may supply `PIX2POINT_TRUSTED_SPLIT_SHA256` from a separately authenticated, previously validated *complete manifest* release. This permits source-only supervised/evaluation and PCA-only jobs without mounting the teacher inventory. DINO and joint still require the matching index and verified targets. A digest computed from the candidate itself provides no independent evidence. `--expected-split-sha256` only pins the already selected bytes between child commands. The repository supplies neither a signed cache release nor a publisher key. Verify any external signature separately. Geometry receipts bind XYZ, algorithm settings and artifact hashes; physical registration and target quality require real-data checks.

## First comparison on seed 0 at 25% labels

| Arm | Pretraining on one DGCNN | Supervised initialization |
|---|---|---|
| `scratch` | None | Fresh DGCNN and segmentation head |
| `dino_only` | Mean cosine distance to aligned frozen DINOv2-S/14 features at visible points | Last encoder and fresh head |
| `geometry_only` | Mean sign-invariant cosine distance to local PCA normals at valid points | Last encoder and fresh head |
| `dino_geometry` | Shared encoder, sum of separately masked DINO and normal losses, both weights 1 | Last shared encoder and fresh head |

The schedule uses 47 pretraining epochs where applicable, 70 common supervised epochs, 1,024 blocks per epoch, 1,024 points per block and batch size 8. The 51 labeled rooms and the complete eligible pretraining pool are shared across arms. All four perform 13-class pointwise segmentation from XYZRGB. The earliest checkpoint attaining maximal full-room Area-5 `miou_13` supplies the separate selected Area-5 report. All 68 rooms serve both selection and reporting. There is no independent test estimate.

**W&B destination gate.** The owner confirmed the human Forge workspace `idl-team48` and project `mso-final`. Project creation belongs to the owner. Nonsecret team history and settings did not establish the SDK base URL or SDK entity. Obtain those two values independently from a team-confirmed SDK configuration or successful team run. Authenticate through the SDK and set the confirmation flag only after checking the complete tuple. [Forge team workspace](https://forge.coreweave.com/wandb/idl-team48) · [W&B environment settings](https://docs.wandb.ai/models/track/environment-variables)

```bash
: "${WANDB_BASE_URL:?team-confirmed HTTPS SDK origin}" "${WANDB_ENTITY:?team-confirmed SDK entity}"
export WANDB_BASE_URL WANDB_ENTITY WANDB_PROJECT=mso-final
export WANDB_MODE=online PIX2POINT_WANDB_CONFIRMED=1 WANDB_ERROR_REPORTING=false
"$PYTHON" -m ditr_dgcnn.comparison --dry-run
"$PYTHON" -m ditr_dgcnn.comparison --preflight
# When the operator has authorized the full comparison:
"$PYTHON" -m ditr_dgcnn.comparison --execute --confirm-benchmark
```

To operate one arm, add `--arm scratch`, `--arm dino_only`, `--arm geometry_only` or `--arm dino_geometry` to each command. Full execution gates all requested phases before the first optimizer step, including deep source/target checks, runtime imports, device visibility, tracking settings and output collisions. Once local gates pass, operator preflight makes a read-only SDK lookup for the existing project. Every online phase repeats that existence check before run initialization and verifies its results after finish. Subsequent arms in the same output root must match the recorded split, study, code and destination. A failed child stops the sequence.

Each of the eleven phases has a distinct run ID under `pix2point-area5-dgcnn-seed0-labels25`. Training logs actual losses, learning rate, attempted/effective updates and valid-target counts. Supervision also logs full-room selection mIoU per epoch and the selected epoch, score and checkpoint SHA. Evaluation logs the selected checkpoint, supervised run ID, point count, accuracy, mIoU and per-class IoUs. Vendor config/TensorBoard sync, console capture, code and machine metadata are disabled. Predictions, paths, datasets and checkpoint files stay local. Output summaries are in `tracking.json`; separate selected reports are in `labels25/area5_benchmark/metrics.json`.

If completion is recorded as `awaiting_readback`, retry the **existing ID** after fixing destination access or waiting for W&B visibility. The verifier compares numeric metrics with bounded precision tolerance and exact identifiers/counts. After a receipt reaches `finished`, inspect the remaining child argument lists in the preview and execute the outstanding phases with their original paths. A full training resume requires the original online run ID, output directory, checkpoint and identical contract.

```bash
"$PYTHON" -m ditr_dgcnn.tracking --verify-finished /path/to/completed/phase/tracking.json
```

Local inventory contained 272 canonical raw room directories and 9,833 nonempty annotation files. The inspected locations lacked a complete registered release, prepared arrays, dense index, PCA targets, real labels25 manifest and final checkpoints. The team NAS was unavailable. The historical Area-3 A100 profile recorded 1,478 MiB peak distillation and 1,462 MiB supervised. It used another protocol and does not establish current AWS throughput. The real eligible-room count, target alignment, normal quality and arm performance remain unmeasured. [Historical hardware and pilot evidence](results/2026-10-22-distill-pilot)
