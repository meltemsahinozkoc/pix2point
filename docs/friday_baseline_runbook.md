# Setup and experiment runbook

Run commands from the repository root. The first experiment compares
`dynamic` and `geometry_limited` DGCNN on the same 25% labeled rooms, with
`static_xyz` as a control. Use matched training seeds 0, 1, and 2.

The October 21 pilot is complete. Start with the
[results report](results/2026-10-21/REPORT.md). Existing `runs/nick-scratch-*`
directories are preserved; use `--output-dir` with a fresh path when repeating
training commands. The commands below also document the original setup.

## Environment

On this server, use the prepared `./.venv/bin/python` environment.
For a fresh checkout, create a Python 3.10 environment:

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python .venv/bin/python -r requirements-baseline.txt
.venv/bin/python -m pytest -q
```

Tested versions: PyTorch 2.4.1+cu121, NumPy 1.26.4, pandas 2.2.3, pytest 8.3.5.
The prepared environment reuses PyTorch from the existing conda environment;
the shared environment was left unchanged. The commands above install a fresh
environment. See [PyTorch's version-specific instructions](https://pytorch.org/get-started/previous-versions/#v241)
if a different CUDA build is needed.

## Data locations

```text
/home/nas3/user/wooseok/DB/S3DIS/
  downloads/                 # archive, SHA256, acquisition record
  Stanford3dDataset_v1.2/     # raw Area_1 ... Area_6
  pix2point-cache/            # room arrays, source hashes, split manifest
  synthetic-smoke/            # generated fixture

/home/nas3/user/wooseok/DB/Stanford2D3DS/
  downloads/                 # later registered-image data
```

Keep downloaded datasets, extracted files, and preprocessing caches on NAS.
Checkpoints, metrics, and config/source snapshots go in the ignored local
`runs/` directory. Update the config paths when using another server.

The loader expects room TXT files and per-object annotations, for example
`Area_1/office_1/Annotations/chair_1.txt`.
S3DIS TXT data is sufficient for the current experiment. Distillation later
needs matching Stanford 2D-3D-S RGB images, camera metadata, and depth.

<details>
<summary>Download data on a new server</summary>

Use the [Stanford S3DIS catalog](https://sdss.redivis.com/datasets/9q3m-9w5pa1a2h)
or the [ETH Zurich mirror](https://cvg-data.inf.ethz.ch/s3dis/).
For the original TXT archive:

```bash
mkdir -p /home/nas3/user/wooseok/DB/S3DIS/downloads
curl --fail --location --retry 2 --continue-at - \
  --output /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip.part \
  https://cvg-data.inf.ethz.ch/s3dis/Stanford3dDataset_v1.2.zip
unzip -tq /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip.part
mv /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip.part /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip
sha256sum /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip > /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip.sha256
unzip -n /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip -d /home/nas3/user/wooseok/DB/S3DIS
```

Save the source URL and acquisition date beside the archive. Agree on original
versus aligned data before comparisons. Camera projection requires the matching
coordinate transform.

For later image-based work, use the
[official 2D-3D-S download information](https://github.com/alexsax/2D-3D-Semantics#download).
Start with the required Area and check free space before downloading and
extracting it.

</details>

## Smoke test

This checks preparation, backward steps, checkpoints, and evaluation with a
small generated dataset on NAS:

```bash
.venv/bin/python scripts/prepare_baseline.py --config configs_exp/nick-baseline/synthetic-smoke.json --synthetic-smoke
OMP_NUM_THREADS=4 .venv/bin/python scripts/train_baseline.py --config configs_exp/nick-baseline/synthetic-smoke.json --output-dir runs/smoke-check
```

Outputs are marked `SYNTHETIC_SMOKE`. Use a new output directory for each run;
existing runs are preserved. These metrics check the implementation, not
S3DIS performance.

## Prepare S3DIS

On this server, all 162 training-pool and 42 validation rooms are already
cached on NAS. The commands below prepare a new checkout or verify the cache.

```bash
export S3DIS_ROOT=/home/nas3/user/wooseok/DB/S3DIS/Stanford3dDataset_v1.2
.venv/bin/python scripts/check_dataset.py --root "$S3DIS_ROOT" --report runs/dataset-readiness.json
.venv/bin/python scripts/prepare_baseline.py --config configs_exp/nick-baseline/scratch-25.json
```

One preparation creates the shared manifest and caches for both label budgets.
It reserves 20% of rooms per training Area for validation and selects nested
25%/100% labeled-room subsets. The split seed is 0; training uses seeds
0/1/2. The 25% subset has 41 rooms and 31.2% of training points. Area 5 is reserved for
final testing and is not parsed by default.

The inventory check verifies the layout. Preparation then parses training and
validation annotations with the strict loader. Malformed rows stop preparation
with a file/row diagnostic. Any repair needs a recorded derived version and
original-row mapping.

Point IDs follow annotation concatenation, which can differ from whole-room
TXT order. Source fingerprints and annotation offsets are saved with each
room cache.

## Train the graph policies

Choose an available GPU with `nvidia-smi`, then run:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/train_baseline.py --config configs_exp/nick-baseline/scratch-25.json
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/train_baseline.py --config configs_exp/nick-baseline/scratch-25-local.json
```

Both configs use the same 25% room subset, seeds, 1,024 points, batch size 4,
k=20, Adam at 0.001, and 30 epochs × 100 updates. Training uses clean RGB.
The local policy selects feature neighbors from 64 XYZ candidates.

The static control uses `scratch-25-static.json`. The six repeat configs
add `-seed1` or `-seed2` to each base name, for example
`scratch-25-local-seed1.json`. They change only `seed` and `output_dir`.
Use an available GPU and a fresh output directory for every run.

These settings give an initial training budget. Check the curves before
drawing conclusions about convergence. Best checkpoints are selected by clean
validation mIoU. Validation covers every raw point once, using fixed shuffled
chunks within XY tiles and masked padding.

## Evaluate RGB corruption

Compare the two best checkpoints at the primary severity:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/train_baseline.py \
  --config configs_exp/nick-baseline/scratch-25.json \
  --eval-only runs/nick-scratch-25-seed0/best.pt --split val \
  --rgb-noise-std 0.10 --noise-seed 0 --output-dir runs/dynamic-sigma010

CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/train_baseline.py \
  --config configs_exp/nick-baseline/scratch-25-local.json \
  --eval-only runs/nick-scratch-25-local-seed0/best.pt --split val \
  --rgb-noise-std 0.10 --noise-seed 0 --output-dir runs/local-sigma010
```

Use the same dynamic checkpoint for clean-graph replay:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/train_baseline.py \
  --config configs_exp/nick-baseline/scratch-25.json \
  --eval-only runs/nick-scratch-25-seed0/best.pt --split val \
  --rgb-noise-std 0.10 --noise-seed 0 --clean-graph-replay \
  --output-dir runs/dynamic-oracle-sigma010
```

Replay requires a clean counterpart and an extra forward pass. Report it as
an oracle diagnostic. For secondary severities 0.05/0.20, keep the noise seed
and use fresh output directories. A clean reevaluation uses noise standard
deviation 0.

The runner preserves raw-point noise across chunks/models and checks checkpoint
compatibility. Training requires zero noise and disables replay.

## Read the results

| Output | Purpose |
|---|---|
| `config.json`, `source_config.json`, `manifest.json` | Effective settings, source config, and room splits. |
| `provenance.json`, `source_snapshot/`, `cache_provenance/` | Environment, code, and data records. |
| `epochs.jsonl` | Training loss and validation curves. |
| `best.pt`, `last.pt` | Best and final checkpoints. |
| `validation.json` | Best-checkpoint validation metrics. |
| `evaluation.json` | Metrics from an evaluation-only run. |

Report clean and corrupted mIoU, their difference, per-class IoU,
`miou_class_count`, coverage, and elapsed time. Use the same room list and
metric policy for every comparison. The [protocol](graph_robustness_protocol.md)
explains the details.

The current run set includes `scratch-25-static.json` and its seed repeats
as graph controls, plus `scratch-100.json` at seed 0 for the larger room
budget. The latter uses the same update count, so it is a fixed-compute
comparison and does not establish convergence. Final Area-5 preparation
requires `--include-test --allow-test`; test evaluation requires
`--split test --allow-test` with a checkpoint. Use these after the
evaluation protocol is fixed.

For the midterm, bring the real training/evaluation outputs, fixed configs and
splits, and a short explanation of the findings. See the
[meeting proposal](nick_meeting_proposal.md) and [setup checks](setup_verification.md).

## Completed artifacts

- Primary endpoints and plots: `docs/results/2026-10-21/REPORT.md`.
- Local checkpoints: `runs/nick-scratch-*/best.pt` and `last.pt`.
- Full summary: `runs/nick-real-summary-v1/`.
- Graph locality: `runs/nick-real-locality-v1/`.
- Exploratory frozen-index replay: `runs/nick-real-replay-interactions-v1/`.

The report includes every seed and severity, per-class IoU, checkpoint hashes,
exact JSON logs, PNG/PDF figures, and analysis-source snapshots. Do not use the
fixed-block diagnostics as full-validation metrics. Distillation and Area-5
final testing are still pending.
