#!/usr/bin/env bash
# Durable baseline preparation/training queue. Never changes prior experiment outputs.
set -euo pipefail
repo=/home/work/minki/pix2point_full_s3dis
work=/home/work/minki/pix2point_full_work
db=/home/work/minki/pix2point_data
export PYTHONPATH="$repo/src"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1 WANDB_MODE=offline
cd "$repo"
if [[ ${1:-cache} == cache ]]; then
  until [[ -f "$work/envs/prep/INSTALL_COMPLETE" ]]; do
    tmux has-session -t pix2point_full_setup || { echo 'SETUP_FAILED: inspect setup-full.log'; exit 1; }
    sleep 15
  done
  hub="$db/torch_hub"
  pin=7764ea0f912e53c92e82eb78a2a1631e92725fc8
  mkdir -p "$hub/checkpoints"
  if [[ ! -f "$hub/checkpoints/dinov2_vits14_pretrain.pth" ]]; then
    cp --reflink=auto "$db/torch_home/hub/checkpoints/dinov2_vits14_pretrain.pth" "$hub/checkpoints/"
  fi
  if [[ ! -d "$hub/facebookresearch_dinov2_$pin" ]]; then
    git clone --no-checkout https://github.com/facebookresearch/dinov2.git "$work/src/dinov2"
    git -C "$work/src/dinov2" checkout --detach "$pin"
    mkdir -p "$hub/facebookresearch_dinov2_$pin"
    git -C "$work/src/dinov2" archive "$pin" | tar -xf - -C "$hub/facebookresearch_dinov2_$pin"
  fi
  source /home/work/minki/common/queue_guard.sh
  guard_gpus KT 0 /home/work/minki/envs/hw3_nmt_py311/bin/python /home/work/minki/gpuroll.py
  "$work/envs/prep/bin/python" -u scripts/kt_cache_ready_rooms.py
elif [[ $1 == train ]]; then
  until [[ -f "$repo/logs/cache-complete.json" && -f "$work/envs/train/INSTALL_COMPLETE" ]]; do
    if ! tmux has-session -t pix2point_full_cache && ! tmux has-session -t pix2point_cache_optimized && [[ ! -f "$repo/logs/cache-complete.json" ]]; then
      echo 'CACHE_FAILED: inspect cache-full.log'; exit 1
    fi
    if ! tmux has-session -t pix2point_full_setup && [[ ! -f "$work/envs/train/INSTALL_COMPLETE" ]]; then
      echo 'SETUP_FAILED: inspect setup-full.log'; exit 1
    fi
    sleep 30
  done
  source /home/work/minki/common/queue_guard.sh
  guard_gpus KT 0 /home/work/minki/envs/hw3_nmt_py311/bin/python /home/work/minki/gpuroll.py
  for budget in 25 100; do
    bash scripts/run_cached_pipeline.sh split --config "configs_exp/kt_full/label$budget.env"
  done
  # Scratch first, matching the requested workflow. One GPU experiment at a time.
  for budget in 25 100; do
    bash scripts/run_cached_pipeline.sh scratch --config "configs_exp/kt_full/label$budget.env"
  done
  bash scripts/run_cached_pipeline.sh distill --config configs_exp/kt_full/label25.env
  for budget in 25 100; do
    bash scripts/run_cached_pipeline.sh finetune --config "configs_exp/kt_full/label$budget.env"
    bash scripts/run_cached_pipeline.sh evaluate --config "configs_exp/kt_full/label$budget.env"
  done
  echo SHARED_BASELINE_QUEUE_COMPLETE
  until [[ -f "$repo/logs/variants-complete.json" ]]; do
    if [[ -f "$repo/logs/variants-error.json" ]]; then
      cat "$repo/logs/variants-error.json"; exit 1
    fi
    sleep 30
  done
  "$work/envs/prep/bin/python" scripts/kt_make_variant_configs.py
  for method in random consistency bilinear patch_reliability joint; do
    for budget in 25 100; do
      bash scripts/run_cached_pipeline.sh split --config "configs_exp/kt_full/${method}${budget}.env"
    done
    bash scripts/run_cached_pipeline.sh distill --config "configs_exp/kt_full/${method}25.env"
    for budget in 25 100; do
      config="configs_exp/kt_full/${method}${budget}.env"
      bash scripts/run_cached_pipeline.sh finetune --config "$config"
      (
        set -a
        source "$config"
        set +a
        "$SYSTEM_PYTHON" scripts/kt_run_stage.py evaluate-finetune --config "$config"
      )
    done
  done
  echo ALL_PATCH_ALIGNMENT_EXPERIMENTS_COMPLETE
else
  echo 'Usage: kt_full_queue.sh cache|train' >&2; exit 2
fi
