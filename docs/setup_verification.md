# Setup checks

Checked on October 21, 2026.

| Check | Result |
|---|---|
| Full test suite with S3DIS enabled | **73 passed**. |
| Train/validation preprocessing | Complete: 162 training-pool and 42 validation rooms cached on NAS. Area 5 is not cached. |
| Downloaded archive | CRC checks passed; SHA256 recorded on NAS. |
| Dataset inventory | 272 rooms in this archive: 162 training, 42 validation, 68 test. The 25% label subset has 41 training rooms. |
| Matched controls | Same 983,181 parameters and identical initial weights within each training seed. Shared split and sampling schedule. |
| Model tests | CPU/CUDA forward/backward, checkpoint compatibility, and matching dynamic-policy outputs. |
| Graph tests | Candidate-restricted kNN, static graphs, clean-graph replay, and neighbor-overlap helper. |
| Data/evaluation tests | Split isolation, nested room budgets, point IDs, cache hashes, padding masks, corruption consistency, and mIoU policy. |
| Synthetic CLI runs | Preparation, all three graph policies, checkpoints, noisy evaluation, and oracle replay passed. Each evaluation counted 345/345 fixture points. |
| Real-data CUDA check | All three policies passed forward/backward and clean/noisy/replay forwards on two 1,024-point blocks from `Area_3/storage_2`. |

The earlier `Area_3/storage_2` check used 93,170 cached points and performed
zero optimizer updates. Fresh CUDA smoke checks for the six repeat configs
also passed at batch size 4 and 1,024 points, including one optimizer step
and clean/noisy/replay forwards. These are functional checks.

All ten real training runs completed with exit 0: three graph policies at
seeds 0/1/2 and the 100% room-budget dynamic control at seed 0. Each completed
30 epochs × 100 updates; best checkpoints use clean validation mIoU.

An independent read-only audit recalculated all 300 epoch and 53 endpoint
confusion matrices. Metrics, per-class counts, exact checkpoint pairing,
clean re-evaluation, and 42-room/39,241,568-point coverage matched. All 63
planned evaluation/diagnostic jobs completed with exit 0. Static seed-0 replay
exactly matched ordinary corrupted evaluation.

All ten fixed-block graph diagnostics passed their invariants. Supplementary
locality counts and 800 exploratory block confusions plus 40 pooled confusions
were also independently checked. The exploratory sample sometimes has 12
rather than 13 IoU classes; this is recorded and does not affect the full-room
13-class results. See the [results report](results/2026-10-21/REPORT.md).

Tested environment: Python 3.10, PyTorch 2.4.1+cu121, NumPy 1.26.4,
pandas 2.2.3, and pytest 8.3.5. Synthetic outputs are marked
`SYNTHETIC_SMOKE`.

The S3DIS archive was downloaded directly to
`/home/nas3/user/wooseok/DB/S3DIS/downloads` from the
[ETH Zurich mirror](https://cvg-data.inf.ethz.ch/s3dis/).
The acquisition record and SHA256 are stored beside the completed archive.
The room manifest is saved in `pix2point-cache/split-seed0-val0p2.json`.
All 204 training/validation rooms are cached. Validation covers 39,241,568
raw points across 42 rooms, with all 13 classes present. The 25% room subset
contains 41/162 rooms and 48,519,478/155,585,856 training points (31.2%).
It also contains all 13 classes.

See the [runbook](friday_baseline_runbook.md) for reproduction commands.
