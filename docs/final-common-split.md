# Final experiments with the common S3DIS split

The final DINO/geometry study now consumes the shared protocol from main commit `9657eefc5915352d5476cdc20ef0ca28a6652594`, including the integrated source preparation and optimized teacher-cache generation. Generate one manifest for each label budget and use the same file across all conditions and training seeds. The removed private Area-5 and Area-3-pilot manifests are no longer runtime inputs.

For Area 5, the shared protocol fixes 204 training-pool rooms and all 68 Area-5 rooms for selection and reporting. Labels25 selects 51 rooms by the common stable hash ranking with subset seed 0; labels100 selects all 204. This replaces the former shuffle with seed 1729. `distill_train` contains exactly the training rooms with verified teacher targets; every excluded room has an explicit `NO_REGISTERED_VIEWS` record. DINO-only, geometry-only and combined pretraining use that same room list. Labeled training membership is independent of teacher availability.

Source metadata, point counts, source-array hashes, teacher index and teacher policy are sealed into the generated manifest and checked before use. Treat a changed source/cache inventory as a new experiment. Old private-protocol checkpoints cannot be resumed into this study.

## Prepare and select the shared manifest

Use this checkout's [full S3DIS preset](../configs/cached_dgcnn/full_s3dis.env.example) and [runbook](cached_dgcnn_baseline.md#full-s3dis-protocol). A separate preparation checkout is no longer needed. Copy the preset to an ignored local file, set actual existing data/runtime paths, and keep `PROTOCOL=area-holdout`, `TEST_AREA=5`, `LABEL_PERCENT=25` and `SUBSET_SEED=0`.

Inspect preparation stages before executing them:

```bash
mkdir -p _mso
cp configs/cached_dgcnn/full_s3dis.env.example _mso/final-data.env
# Edit _mso/final-data.env with your DB_ROOT and prepared environment paths.
bash scripts/run_cached_pipeline.sh prepare --config _mso/final-data.env --dry-run
bash scripts/run_cached_pipeline.sh cache --config _mso/final-data.env --dry-run
bash scripts/run_cached_pipeline.sh split --config _mso/final-data.env --dry-run
```

When inputs and paths are correct, run the same three individual stages without `--dry-run`. They prepare source arrays, verify/reuse teacher caches, and generate the manifest; they do not launch student training. The `setup` stage is available when runtime setup is needed. Do not use `all` or `train` to prepare a final study: those stages also execute the main baseline experiments. Final training remains behind the final launcher's `--execute` gate.

Preparation retains all 272 source rooms and all seven registered-area folders, including Area 5a/5b. The preset defaults to `CACHE_AREAS=train`: teacher targets are computed only for Areas 1, 2, 3, 4 and 6. Its complete 272-room index explicitly records held-out rooms as `NOT_REQUESTED`; these are not no-view exclusions. Every requested training room must be verified or explicitly `NO_REGISTERED_VIEWS`. A historical 23-room Area-3 index is insufficient.

The shared path also retains main's invocation-local integrity checks, batched teacher inference, CUDA correspondence projection and automatic aggregation fallback. Point IDs, visibility rules, raw-coordinate registration, frozen DINOv2-S policy and cache receipts come directly from main. No final-specific source or teacher preprocessing is introduced.

Existing complete all-Area indexes remain usable. Use `CACHE_AREAS=all` for a common cache intended for six-fold aggregation. A train-scoped index and an all-Area index have different sealed identities: never relabel one as the other or reuse checkpoints across changed source/teacher receipts. Keep existing caches untouched and choose new output paths when regeneration is needed.

After preparation, set the existing absolute paths in [local.env.example](../configs/final/local.env.example). From this checkout, generate the manifests using the imported common protocol implementation:

```bash
cp configs/final/local.env.example _mso/final.env
# Edit _mso/final.env to match the source/index paths prepared above.
source _mso/final.env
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

This integration shares source preparation, teacher caching, data membership and seals with main. Contracts record the integrated main revision as `base_main_sha`; the implementation commit is recorded separately. The final study retains its 1,024 points per block, 1,024 samples per epoch and full-room checkpoint selection. Main's full preset uses different sampling budgets and validation-block selection. Consequently these runs are not automatically compute-matched reproductions of main's baseline. The normal objective and its provisional scale/weight also remain final-study choices.

Area 5 still selects checkpoints and supplies the reported benchmark score. Describe results as selected Area-5 performance; do not claim an untouched test estimate. The final workflow currently supports Area 5, although the common manifest generator supports six folds. Final evaluation writes its own report schema; those reports cannot be passed directly to the imported common six-fold aggregator. Use the main workflow's validated reports for that aggregator.

The earlier [scientific audit](reviews/2026-11-10-scientific-validity.md) records the pre-integration protocol and its limitations. This document supersedes its private subset seed and fixed pretraining-room assumptions. No real common manifest was generated during this integration: the user must supply the generated manifest backed by the existing complete source/index receipts. Tests use synthetic receipts. No full experiment or real-data registration certification was performed.
