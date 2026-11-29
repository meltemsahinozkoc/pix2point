#!/usr/bin/env bash
set -euo pipefail
cd /home/work/minki/pix2point_full_s3dis
source /home/work/minki/common/queue_guard.sh
guard_gpus KT 0 /home/work/minki/envs/hw3_nmt_py311/bin/python /home/work/minki/gpuroll.py
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1 WANDB_MODE=offline
(
  flock -x 9
  set -a
  source configs_exp/kt_full/label25.env
  set +a
  "$SYSTEM_PYTHON" scripts/kt_run_stage.py evaluate-scratch --config configs_exp/kt_full/label25.env
) 9>logs/full-evaluation.lock
/home/work/minki/pix2point_full_work/envs/prep/bin/python - <<'PY'
import json
from pathlib import Path
from aligned_data.config import write_json
path=Path('logs/parallel-train-state.json')
state=json.loads(path.read_text())
state['scratch25'].update(status='COMPLETE',exit=0,evaluation_recovered=True)
write_json(path,state)
print('SCRATCH25_RECOVERED_EVALUATION_COMPLETE',flush=True)
PY
