# Setup checks

Checked on October 21, 2026.

| Check | Result |
|---|---|
| Full test suite with S3DIS enabled | **55 passed**. |
| Downloaded archive | CRC checks passed; SHA256 recorded on NAS. |
| Dataset inventory | 272 rooms in this archive: 162 training, 42 validation, 68 test. The 25% label subset has 41 training rooms. |
| Model tests | CPU/CUDA forward/backward, checkpoint compatibility, and matching dynamic-policy outputs. |
| Graph tests | Candidate-restricted kNN, static graphs, clean-graph replay, and neighbor-overlap helper. |
| Data/evaluation tests | Split isolation, nested room budgets, point IDs, cache hashes, padding masks, corruption consistency, and mIoU policy. |
| Synthetic CLI runs | Preparation, all three graph policies, checkpoints, noisy evaluation, and oracle replay passed. Each evaluation counted 345/345 fixture points. |
| Real-data CUDA check | All three policies passed forward/backward and clean/noisy/replay forwards on two 1,024-point blocks from `Area_3/storage_2`. |

The real room contains 93,170 points. Its cache is on NAS. The functional check
performed zero optimizer updates; trained baseline results are still pending.

Tested environment: Python 3.10, PyTorch 2.4.1+cu121, NumPy 1.26.4,
pandas 2.2.3, and pytest 8.3.5. Synthetic outputs are marked
`SYNTHETIC_SMOKE`.

The S3DIS archive was downloaded directly to
`/home/nas3/user/wooseok/DB/S3DIS/downloads` from the
[ETH Zurich mirror](https://cvg-data.inf.ethz.ch/s3dis/).
The acquisition record and SHA256 are stored beside the completed archive.
The room manifest is saved in `pix2point-cache/split-seed0-val0p2.json`.
One real room has been cached. Follow the [runbook](friday_baseline_runbook.md)
to prepare the remaining training/validation cache and run the experiment.
