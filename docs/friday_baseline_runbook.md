# Friday runbook: independent graph robustness pilot

Run commands from the repository root. This branch reuses Meltem's S3DIS loader
and DGCNN from `mso-explore@dd3bccd`. The runner is a small handoff to the shared
training workstream. Nick's experiment compares graph policies and RGB
corruption; distillation is a later extension, not an implemented result.

## 1. Environment

Tested baseline: Python 3.10, PyTorch 2.4.1+cu121, NumPy 1.26.4,
pandas 2.2.3, pytest 8.3.5. No custom CUDA extensions are needed.

For a fresh checkout:

```bash
uv venv --python 3.10 .venv
uv pip install --python .venv/bin/python torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --python .venv/bin/python -r requirements-baseline.txt
.venv/bin/python -m pytest -q
```

The environment already prepared on Nick's server is `./.venv`. It reuses the
existing PyTorch installation through `--system-site-packages`, with NumPy,
pandas, and pytest installed inside the project environment. The shared conda
environment was not modified. The fresh-checkout instructions above install an
independent environment instead. CUDA build selection follows the
[official PyTorch installation instructions](https://pytorch.org/get-started/previous-versions/#v241).

## 2. Data belongs on NAS

```text
/home/nas3/user/wooseok/DB/
  S3DIS/
    downloads/                         # original archives + checksum/source record
    Stanford3dDataset_v1.2/             # raw Area_1 ... Area_6
    pix2point-cache/                    # derived room arrays + source hashes + split manifest
    synthetic-smoke/                    # generated test fixture; not S3DIS results
  Stanford2D3DS/
    downloads/
    ...                                # separately acquired registered RGB/pose/depth
```

Do not download or extract datasets into this checkout, `/tmp`, or local
`~/Downloads`. Training artifacts such as checkpoints, metrics, and source/config
snapshots may remain in the ignored `runs/` directory; raw data and preprocessing
caches stay on NAS. Configs contain explicit NAS paths. If moving to another
machine, copy the config and change those paths deliberately.

S3DIS TXT files are enough for a supervised baseline. They are **not** a complete
2D-to-3D distillation dataset. The expected loader layout is:

```text
Stanford3dDataset_v1.2/Area_1/office_1/office_1.txt
Stanford3dDataset_v1.2/Area_1/office_1/Annotations/chair_1.txt
```

The authoritative S3DIS catalog is
[Stanford's Redivis page](https://sdss.redivis.com/datasets/9q3m-9w5pa1a2h).
An accessible academic mirror is the
[ETH Zurich S3DIS directory](https://cvg-data.inf.ethz.ch/s3dis/), including the
[original ReadMe](https://cvg-data.inf.ethz.ch/s3dis/ReadMe.txt).
For the original TXT archive, download directly to NAS:

```bash
mkdir -p /home/nas3/user/wooseok/DB/S3DIS/downloads
curl --fail --location --retry 2 --continue-at - \
  --output /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip.part \
  https://cvg-data.inf.ethz.ch/s3dis/Stanford3dDataset_v1.2.zip
```

After a successful download, check archive integrity, rename the completed
file, and extract to NAS. Never treat a `.part` file as complete:

```bash
unzip -tq /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip.part
mv /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip.part /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip
sha256sum /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip > /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip.sha256
unzip -n /home/nas3/user/wooseok/DB/S3DIS/downloads/Stanford3dDataset_v1.2.zip -d /home/nas3/user/wooseok/DB/S3DIS
```

The locally computed SHA256 records the downloaded bytes; archive CRC checks
and a self-computed hash do not independently authenticate a release. Record
the source URL, date, archive version, and provider checksum if available.
Agree with the team on **original vs aligned** data before comparative runs.
Aligned data needs its corresponding coordinate transform before using cameras.

For registered 2D assets, start from the
[official 2D-3D-S repository](https://github.com/alexsax/2D-3D-Semantics#download)
or [Stanford's 2D-3D-S catalog](https://sdss.redivis.com/datasets/f304-a3vhsvcaf).
The official repository describes area-wise downloads and a license agreement.
It lists roughly 110 GB without global XYZ images and 766 GB with them. NAS had
about 129 GB free when setup began: first acquire S3DIS, then only a selected
2D Area if needed, checking archive-plus-extraction space. The 2D dataset's
`area_5a/area_5b` naming also requires an explicit mapping to S3DIS Area 5.

## 3. Verify the pipeline without real data

```bash
.venv/bin/python scripts/prepare_baseline.py --config configs_exp/nick-baseline/synthetic-smoke.json --synthetic-smoke
OMP_NUM_THREADS=4 .venv/bin/python scripts/train_baseline.py --config configs_exp/nick-baseline/synthetic-smoke.json
```

The fixture and its cache are generated on NAS. This bounded smoke test checks
preparation, sampling, backward/optimizer steps, checkpoint writing, and
held-out all-point evaluation. Its metrics are tagged `SYNTHETIC_SMOKE` and
must not enter a S3DIS results table. Runs refuse to overwrite an existing
output directory; use a new output path in a copied config for another smoke.

## 4. Prepare real data and freeze splits

```bash
export S3DIS_ROOT=/home/nas3/user/wooseok/DB/S3DIS/Stanford3dDataset_v1.2
.venv/bin/python scripts/check_dataset.py --root "$S3DIS_ROOT" --report runs/dataset-readiness.json
.venv/bin/python scripts/prepare_baseline.py --config configs_exp/nick-baseline/scratch-25.json
.venv/bin/python scripts/prepare_baseline.py --config configs_exp/nick-baseline/scratch-100.json
```

Readiness does not prove that all annotation rows parse or that cameras align.
Preparation parses the selected training/validation rooms with the strict
inherited loader. A malformed annotation stops the process with a file/row
diagnostic; there is no silent dropping or repair. Agree on a versioned derived
repair and preserve original point-ID mapping if a repair becomes necessary.

The manifest reserves complete validation rooms from Areas 1, 2, 3, 4, and 6
using `split_seed=0` and `val_fraction=0.2`. Label fractions select **rooms**
from the remaining training pool, with a nested deterministic 25% subset.
Freeze and share the manifest before training. Preserve the entire unlabeled
training pool for later distillation; the scratch label subset does not change
which rooms belong to that pool. Area 5 is listed as test but not parsed or
used by the default preparation/training path.

Room caches carry source fingerprints. The source row order is annotation
concatenation, not whole-room-file order. Source or configuration changes must
be reflected in provenance rather than reusing an incompatible target cache.
The graph experiment preserves these raw point IDs through every corruption
and evaluation chunk; see the [protocol](graph_robustness_protocol.md).

## 5. Train the two primary models

Use one available GPU. Check current availability with `nvidia-smi`; do not
assume the four GPUs observed during setup will remain free.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/train_baseline.py --config configs_exp/nick-baseline/scratch-25.json
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/train_baseline.py --config configs_exp/nick-baseline/scratch-25-local.json
```

Both use the identical 25% room subset, initialization/sample seed, 1,024 points, batch size 4, k=20, Adam at 0.001,
30 epochs, and 100 updates per epoch. These are explicit **midterm pilot**
settings, not claimed convergence or a published DGCNN reproduction. Training
uses the existing XYZRGB block sampler. The backbone intentionally differs
from reference S3DIS implementations using 9 input channels.

`scratch-25.json` uses `dynamic`; `scratch-25-local.json` uses
`geometry_limited`, choosing feature neighbors among 64 XYZ candidates.
The learned layers and parameter counts match. Training uses clean RGB only.
If time remains, the matched `scratch-25-static.json` control and
`scratch-100.json` label-budget condition are available. Finish the primary
two-model comparison before adding those conditions.

Validation evaluates all annotation-derived points in the reserved rooms by
deterministic spatial tiles/chunks, masks padding, and aggregates one confusion
count per raw point. It is a full-coverage validation protocol, not the paper's
multi-vote benchmark protocol. Select `best.pt` by validation mIoU. Do not tune
anything on Area 5.

Keep these output files together:

- `config.json`, `source_config.json`, `manifest.json`: effective settings and exact splits.
- `provenance.json`, `source_snapshot/`: environment/code/data/config evidence.
- `epochs.jsonl`: training loss and validation curves as machine-readable data.
- `best.pt`, `last.pt`: selected and final checkpoints.
- `validation.json`: aggregate confusion, per-class metrics, and coverage.

Use the metric's declared absent-class policy and report its contributing class
count. Do not compare numbers from different room sets, class conventions,
point coverage, or inference protocols as if they were the same benchmark.

## 6. Evaluate corruption and clean-graph replay

The runner accepts a fresh output directory for checkpoint evaluation.
First compare the primary severity on the two selected checkpoints:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/train_baseline.py \
  --config configs_exp/nick-baseline/scratch-25.json \
  --eval-only runs/nick-scratch-25-seed0/best.pt --split val \
  --rgb-noise-std 0.10 --noise-seed 0 --output-dir runs/nick-dynamic-sigma010-seed0
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/train_baseline.py \
  --config configs_exp/nick-baseline/scratch-25-local.json \
  --eval-only runs/nick-scratch-25-local-seed0/best.pt --split val \
  --rgb-noise-std 0.10 --noise-seed 0 --output-dir runs/nick-local-sigma010-seed0
```

Then use the **same dynamic checkpoint** and same corrupted input with clean
graphs replayed. This is an oracle diagnostic requiring the clean counterpart:

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv/bin/python scripts/train_baseline.py \
  --config configs_exp/nick-baseline/scratch-25.json \
  --eval-only runs/nick-scratch-25-seed0/best.pt --split val \
  --rgb-noise-std 0.10 --noise-seed 0 --clean-graph-replay \
  --output-dir runs/nick-dynamic-oracle-sigma010-seed0
```

The runner checks checkpoint/config compatibility and forbids noise or replay
during training. Geometry, labels, blocks, padding, and noise draws are fixed.
Each raw point gets one stable Gaussian draw, scaled by severity and clipped
to [0,1]. Replaying clean graphs performs an extra clean forward pass; report
it separately from a deployable single-pass method. For secondary severities
0.05/0.20, use fresh output directories and the same noise seed.

Clean best-checkpoint metrics are already saved as `validation.json`; an
explicit clean reevaluation uses the same command with `--rgb-noise-std 0`
and a fresh `--output-dir`. Report clean/absolute corrupted mIoU as well as
the difference. See the [protocol](graph_robustness_protocol.md) for interpretation.

Each fresh directory receives `evaluation.json` and provenance. Test evaluation
requires an explicit `--split test --allow-test` opt-in after the complete
protocol is locked; it is not part of the Friday smoke/setup check.

## 7. Evidence to bring to the midterm

| Evidence | What it establishes |
|---|---|
| Passing loader/model/baseline tests and synthetic smoke | Implementation and artifact path work; no real-data accuracy claim. |
| Real dataset readiness, parsing, manifest, provenance | The selected data and protocol are usable and reproducible. |
| A completed real scratch run with full-room validation | Initial held-out evidence at the declared room budget/update count. |
| Matched dynamic / geometry-limited clean and corrupted metrics | Initial test of Nick's independent research question. |
| Same-checkpoint clean-graph replay result | Oracle intervention on graph routing, not a deployment result. |
| Teacher/loss prototype or explicit blocker | Separate progress on the course's later distillation pipeline. |

Do not fill missing entries with one-batch training accuracy or synthetic mIoU.
Hand the scripts, manifest, and result artifacts to Sriram so later comparisons
use one agreed trainer/protocol. Review [Nick's proposal](nick_meeting_proposal.md)
for the independent question and the limits on claims.
