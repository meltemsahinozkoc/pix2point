# Setup verification — October 21, 2026

This is implementation evidence for Nick's proposal branch, not a table of
real S3DIS baseline results.

## Verified

- Python 3.10, PyTorch 2.4.1+cu121, NumPy 1.26.4, pandas 2.2.3, pytest 8.3.5.
- `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 .venv/bin/python -m pytest -q`:
  **52 passed, 2 skipped** before making real data available. The skips are the
  inherited real-data checks, not silently failing tests.
- CPU/CUDA model forward/backward and parameter/state-dict compatibility.
  Dynamic-policy output equals the inherited DGCNN after loading the same weights.
- Candidate-restricted kNN, graph constraints, fixed-graph replay, split isolation,
  nested room budgets, raw point IDs, source/cache hashes, absent-class metrics,
  output overwrite prevention, and raw-point-bound corruption.
- CLI synthetic preparation, CPU/CUDA dynamic training, CUDA geometry-limited
  and static training, checkpoint reload, noisy evaluation, and oracle replay.
  Each synthetic evaluation covered **345/345 held-out fixture points**.
- Invalid negative/NaN RGB noise and negative noise seed are rejected before
  starting a run. Training rejects corrupted input and graph replay.

The generated smoke dataset/cache is under NAS; its outputs are tagged
`SYNTHETIC_SMOKE`. Functional checks use small inputs; they do not establish
convergence, robustness gains, realistic camera failure, or publication novelty.

## Real-data continuation

The original S3DIS archive is being prepared directly under
`/home/nas3/user/wooseok/DB/S3DIS`, from the
[ETH Zurich academic mirror](https://cvg-data.inf.ethz.ch/s3dis/).
Acquisition/CRC/hash evidence is recorded beside the archive when extraction
finishes. Real-data readiness and parsing must pass before the supplied
training commands are used. No held-out real-data score or distillation result
is claimed here.

Read the [proposal](nick_meeting_proposal.md), then follow the
[runbook](friday_baseline_runbook.md). The [protocol](graph_robustness_protocol.md)
defines the actual comparison and its limits.
