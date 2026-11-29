#!/usr/bin/env bash
set -euo pipefail
cd /home/work/minki/pix2point_full_s3dis
stage=$1
config=$2
export PIX2POINT_LOCAL_CACHE_ROOT=/home/work/pix2point_local_cache_61549c9
if [[ $stage == evaluate-* ]]; then
  (
    flock -x 9
    set -a
    source "$config"
    set +a
    "$SYSTEM_PYTHON" scripts/kt_run_stage.py "$stage" --config "$config"
  ) 9>logs/full-evaluation.lock
else
  bash scripts/run_cached_pipeline.sh "$stage" --config "$config"
fi
