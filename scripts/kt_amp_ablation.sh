#!/usr/bin/env bash
set -euo pipefail
cd /home/work/minki/pix2point_full_s3dis
source /home/work/minki/common/queue_guard.sh
guard_gpus KT 0 /home/work/minki/envs/hw3_nmt_py311/bin/python /home/work/minki/gpuroll.py
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1 WANDB_MODE=offline
config=configs_exp/kt_full/amp_scratch25.env
bash scripts/run_cached_pipeline.sh scratch --config "$config"
(
  flock -x 9
  set -a
  source "$config"
  set +a
  "$SYSTEM_PYTHON" scripts/kt_run_stage.py evaluate-scratch --config "$config"
) 9>logs/full-evaluation.lock
/home/work/minki/pix2point_full_work/envs/prep/bin/python - <<'PY'
import json
from pathlib import Path
root=Path('/home/work/minki/pix2point_data/pix2point-runs')
names={'fp32':'full-main61549c9-area5-label25-subset0-seed0',
       'amp_fp16':'full-main61549c9-area5-label25-subset0-seed0-amp-fp16'}
out={}
for mode,name in names.items():
    run=root/name
    receipt=json.loads((run/'scratch/pipeline-settings.json').read_text())
    metrics=json.loads((run/'evaluate-scratch-test/metrics.json').read_text())
    out[mode]=dict(settings=receipt['settings'],split_sha256=receipt['split_sha256'],
                   config_sha256=receipt['config_sha256'],metrics=metrics)
settings={k:{a:b for a,b in v['settings'].items() if a!='ENABLE_AMP'} for k,v in out.items()}
assert settings['fp32']==settings['amp_fp16']
assert out['fp32']['split_sha256']==out['amp_fp16']['split_sha256']
assert out['fp32']['config_sha256']==out['amp_fp16']['config_sha256']
Path('logs/amp-ablation-comparison.json').write_text(json.dumps(out,indent=2)+'\n')
print('AMP_ABLATION_TRAIN_AND_EVALUATION_COMPLETE',flush=True)
PY
