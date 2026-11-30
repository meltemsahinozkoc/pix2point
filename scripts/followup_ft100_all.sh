#!/usr/bin/env bash
# 100% fine-tune -> evaluation for rgbd, relation, region, all three at once on this GPU.
# Same configs the KT2 queue would have used (configs_exp/kt2_followup20261119b/<method>100.env),
# starting from each method's 47-epoch distilled encoder. Never resumes: refuses a run that already exists.
set -uo pipefail
cd "$(dirname "$0")/.."
L=logs/followup20261119b; mkdir -p $L
C=/home/work/minki/pix2point_data/block_cache
R=/home/work/minki/pix2point_data/pix2point-runs
HOST=${HOST_TAG:-$(hostname)}

for m in rgbd relation region; do
  run=$R/full-main61549c9-followup20261119b-area5-$m-label100-subset0-seed0-postval10
  enc=$R/full-main61549c9-followup20261119b-area5-$m-label25-subset0-seed0/distill/model/encoder_last.pth
  [[ -f $enc ]] || { echo "missing distilled encoder: $enc"; exit 1; }
  [[ -e $run/finetune ]] && { echo "already exists (will not resume): $run/finetune"; exit 1; }
  [[ -f configs_exp/kt2_followup20261119b/${m}100.env ]] || { echo "missing config ${m}100.env"; exit 1; }
done

chain() {
  local m=$1 cfg=configs_exp/kt2_followup20261119b/${1}100.env
  for stage in finetune evaluate-finetune; do
    local log=$L/$m.finetune100.log
    [[ $stage == evaluate-finetune ]] && log=$L/$m.finetune100.eval.log
    echo "{\"host\": \"$HOST\", \"method\": \"$m\", \"stage\": \"$stage\", \"start\": \"$(date)\"}" >> $L/ft100_all.log
    env PYTHONPATH=$PWD/src CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        NO_ALBUMENTATIONS_UPDATE=1 WANDB_MODE=offline PIX2POINT_BLOCK_CACHE=$C/distill47:$C/ft25:$C/ft100 \
        bash scripts/kt_fresh_stage.sh $stage $cfg > $log 2>&1
    local code=$?
    echo "{\"host\": \"$HOST\", \"method\": \"$m\", \"stage\": \"$stage\", \"exit\": $code, \"end\": \"$(date)\"}" >> $L/ft100_all.log
    [[ $code == 0 ]] || return $code
  done
}

for m in rgbd relation region; do
  chain $m &
  sleep 60   # stagger start-up (room loading, CUDA init)
done
wait
