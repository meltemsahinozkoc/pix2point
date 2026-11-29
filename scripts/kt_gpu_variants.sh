#!/usr/bin/env bash
set -euo pipefail
repo=/home/work/minki/pix2point_full_s3dis
until [[ -f "$repo/logs/gpu-assist-ready-shard0.json" && -f "$repo/logs/gpu-assist-ready-shard1.json" ]]; do
  sleep 5
done
source /home/work/minki/common/queue_guard.sh
guard_gpus KT 0 /home/work/minki/envs/hw3_nmt_py311/bin/python /home/work/minki/gpuroll.py
cd "$repo"
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
exec /home/work/minki/pix2point_full_work/envs/prep/bin/python -u scripts/kt_gpu_variants.py
