#!/usr/bin/env bash
set -euo pipefail
cd /home/work/minki/pix2point_full_s3dis
source /home/work/minki/common/queue_guard.sh
guard_gpus KT 0 /home/work/minki/envs/hw3_nmt_py311/bin/python /home/work/minki/gpuroll.py
export PYTHONPATH="$PWD/src" CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NO_ALBUMENTATIONS_UPDATE=1 WANDB_MODE=offline
export PIX2POINT_LOCAL_CACHE_ROOT=/home/work/pix2point_local_cache_61549c9
/home/work/minki/pix2point_full_work/envs/prep/bin/python -u scripts/kt_fresh_campaign.py "$@"
