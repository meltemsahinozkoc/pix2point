# Final experiments with the common S3DIS split

The final DINO/geometry study now consumes the shared protocol from main commit `61549c93147ade16d05cfe6a74d47d35dda501dc`. Generate one manifest for each label budget and use the same file across all conditions and training seeds. The removed private Area-5 and Area-3-pilot manifests are no longer runtime inputs.

For Area 5, the shared protocol fixes 204 training-pool rooms and all 68 Area-5 rooms for selection and reporting. Labels25 selects 51 rooms by the common stable hash ranking with subset seed 0; labels100 selects all 204. This replaces the former shuffle with seed 1729. `distill_train` contains exactly the training rooms with verified teacher targets; every excluded room has an explicit `NO_REGISTERED_VIEWS` record. DINO-only, geometry-only and combined pretraining use that same room list. Labeled training membership is independent of teacher availability.

Source metadata, point counts, source-array hashes, teacher index and teacher policy are sealed into the generated manifest and checked before use. Treat a changed source/cache inventory as a new experiment. Old private-protocol checkpoints cannot be resumed into this study.

## Prepare and select the shared manifest

Prepare source arrays and the complete 272-room teacher index using a separate checkout at main `61549c9`, following its [full S3DIS runbook](https://github.com/meltemsahinozkoc/pix2point/blob/61549c93147ade16d05cfe6a74d47d35dda501dc/docs/cached_dgcnn_baseline.md). That preparation handles all seven registered-area folders, including Area 5a/5b. This final checkout's `scripts/run_cached_pipeline.sh` remains the legacy launcher; it does not implement the common full preparation workflow. A historical 23-room Area-3 index cannot generate the common manifest.

After preparation, set the existing absolute paths in [local.env.example](../configs/final/local.env.example). From this review/final checkout, generate the manifests using the imported common protocol implementation:

```bash
export PYTHONPATH="$PWD/src:$DITR_ROOT"
export SPLIT_ROOT=/absolute/path/to/common/splits

"$PYTHON" -m ditr_dgcnn.protocol create \
  --source-root "$S3DIS_CACHE_ROOT" --teacher-index "$ALIGNED_INDEX" \
  --test-area 5 --label-percent 25 --subset-seed 0 \
  --output "$SPLIT_ROOT/area5-label25-subset0.json"

"$PYTHON" -m ditr_dgcnn.protocol create \
  --source-root "$S3DIS_CACHE_ROOT" --teacher-index "$ALIGNED_INDEX" \
  --test-area 5 --label-percent 100 --subset-seed 0 \
  --output "$SPLIT_ROOT/area5-label100-subset0.json"

export S3DIS_SPLIT="$SPLIT_ROOT/area5-label25-subset0.json"
```

Prepare geometry with this same manifest if it is missing, then check the pretraining inputs:

```bash
"$PYTHON" -m ditr_dgcnn.final prepare-geometry --labels 25 --execute
"$PYTHON" -m ditr_dgcnn.final preflight \
  --condition dino_geometry --labels 25 --stage pretrain --deep
```

`S3DIS_SPLIT` and `--split-manifest` are interchangeable selectors. The requested `--labels` must match the manifest's percentage; the subset seed must match the study. For each job, inspect `--dry-run`, then use a fresh output directory and the existing explicit `--execute` gate. For example:

```bash
"$PYTHON" -m ditr_dgcnn.final pretrain --condition dino_geometry \
  --seed 0 --labels 25 --output "$FINAL_OUTPUT_ROOT/dino_geometry/seed0/pretrain" --dry-run
```

Fine-tuning additionally requires `--encoder`; scratch does not. The same pretrained encoder can serve labels25 and labels100 when the source/teacher inventory, held-out area, condition, model, training seed and study agree. Change `S3DIS_SPLIT` and `--labels` together for labels100. Keep separate supervised outputs and use the corresponding manifest for checkpoint evaluation.

## What is shared and what still differs

This integration shares data membership and seals with main. The final study retains its 1,024 points per block, 1,024 samples per epoch and full-room checkpoint selection. Main's full preset uses different sampling budgets and validation-block selection. Consequently these runs are not automatically compute-matched reproductions of main's baseline. The normal objective and its provisional scale/weight also remain final-study choices.

Area 5 still selects checkpoints and supplies the reported benchmark score. Describe results as selected Area-5 performance; do not claim an untouched test estimate. The final workflow currently supports Area 5, although the common manifest generator supports six folds. Final evaluation writes its own report schema; those reports cannot be passed directly to the imported common six-fold aggregator. Use the main workflow's validated reports for that aggregator.

The earlier [scientific audit](reviews/2026-11-10-scientific-validity.md) records the pre-integration protocol and its limitations. This document supersedes its private subset seed and fixed pretraining-room assumptions. No real common manifest was generated during this integration: the user must supply the generated manifest backed by the existing complete source/index receipts. Tests use synthetic receipts. No full experiment or real-data registration certification was performed.
