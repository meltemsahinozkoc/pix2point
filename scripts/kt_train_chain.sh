#!/usr/bin/env bash
set -euo pipefail
cd /home/work/minki/pix2point_full_s3dis
export PIX2POINT_LOCAL_CACHE_ROOT=/home/work/pix2point_local_cache_61549c9
name=$1
split_one() {
  (
    flock -x 8
    bash scripts/run_cached_pipeline.sh split --config "$1"
  ) 8>logs/full-split.lock
}
evaluate_one() {
  local config=$1 stage=$2
  (
    flock -x 9
    set -a
    source "$config"
    set +a
    "$SYSTEM_PYTHON" scripts/kt_run_stage.py "$stage" --config "$config"
  ) 9>logs/full-evaluation.lock
}
if [[ $name == scratch25 || $name == scratch100 ]]; then
  budget=${name#scratch}
  config="configs_exp/kt_full/label${budget}.env"
  split_one "$config"
  bash scripts/run_cached_pipeline.sh scratch --config "$config"
  evaluate_one "$config" evaluate-scratch
else
  prefix=$name
  [[ $name != baseline ]] || prefix=label
  for budget in 25 100; do
    split_one "configs_exp/kt_full/${prefix}${budget}.env"
  done
  bash scripts/run_cached_pipeline.sh distill --config "configs_exp/kt_full/${prefix}25.env"
  for budget in 25 100; do
    config="configs_exp/kt_full/${prefix}${budget}.env"
    bash scripts/run_cached_pipeline.sh finetune --config "$config"
    evaluate_one "$config" evaluate-finetune
  done
fi
echo "CHAIN_COMPLETE $name"
