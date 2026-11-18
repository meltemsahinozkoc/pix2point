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

After preparation, set the existing absolute paths in [local.env.example](../configs/final/local.env.example). Point `S3DIS_SPLIT` to the labels25 file from the split stage. The cohort check below also generates that file if it is missing.

```bash
test -e _mso/final.env || cp configs/final/local.env.example _mso/final.env
# Set the matching source, index, split, geometry, output and runtime paths.
source _mso/final.env
export PYTHONPATH="$PWD/src:$DITR_ROOT"
```

## First comparison on seed 0 at 25% labels

Use the labels25 manifest for all eleven jobs. The labels100 manifest is optional for this comparison. The three pretrained arms each use every eligible room in `distill_train`. Each trains its own DGCNN with the same sampling schedule. The joint arm feeds one encoder embedding to both pretraining heads.

| Condition | Pretraining target and loss | Supervised initialization |
|---|---|---|
| `scratch` | None | Fresh encoder and segmentation head |
| `dino_only` | Visible points with aligned frozen 384-D DINOv2-S/14 targets, mean cosine distance | Last encoder and fresh segmentation head |
| `geometry_only` | Valid local PCA normals from source XYZ, mean of 1 − absolute cosine | Last encoder and fresh segmentation head |
| `dino_geometry` | Sum of the two independently masked means, both weights 1 | Last shared encoder and fresh segmentation head |

**Cohort gate on current final.** The separate audit commit `38e7169` checks both included and excluded rooms against the sealed teacher index. On `626530f`, a manifest can move a verified room to `distill_exclusions` with reason `NO_REGISTERED_VIEWS` and still pass split validation and preflight. Even a deep check only reads targets for the remaining rooms. Geometry-only uses the manifest without opening the teacher cache. This can silently reduce the pool in all three arms. The audit also supports geometry-only verification from an index or a previously trusted digest. Its default manifest-only mode still leaves membership unverified.

On this branch, rederive the **entire selected manifest** from the trusted source and index before preparing normals or starting a study job. The existing `protocol create` command below compares against an existing output and fails if it differs. Keep the verified file and index fixed across the sequence. A missing inventory, a mismatch, or a failed preflight blocks launch. The count of eligible rooms comes from this comparison.

```bash
# Bash, from the repository root, with the final environment sourced as above.
set -eu
: "${S3DIS_SPLIT:?}" "${ALIGNED_INDEX:?}" "${S3DIS_CACHE_ROOT:?}" "${GEOMETRY_ROOT:?}" "${FINAL_OUTPUT_ROOT:?}"
"$PYTHON" -m ditr_dgcnn.protocol create --source-root "$S3DIS_CACHE_ROOT" \
  --teacher-index "$ALIGNED_INDEX" --test-area 5 --label-percent 25 --subset-seed 0 \
  --output "$S3DIS_SPLIT"
seals=$(sha256sum -- "$S3DIS_SPLIT" "$ALIGNED_INDEX")
printf '%s\n' "$seals"  # retain with the run records
final() {
  printf '%s\n' "$seals" | sha256sum --check --status || return 1
  "$PYTHON" -m ditr_dgcnn.final "$@" --backbone dgcnn --seed 0 --labels 25 \
    --split-manifest "$S3DIS_SPLIT"
}
final prepare-geometry --dry-run
```

If normal caches are missing, `final prepare-geometry --execute` builds them in the separate geometry root. The joint deep preflight checks both sets of target arrays on the entire shared pretraining list. The supervised deep preflight checks the source arrays for all 51 labeled rooms and all 68 selection rooms. Physical alignment and normal quality require inspection of real view registration, coverage and representative normal estimates.

```bash
check_inputs() {
  final preflight --stage pretrain --condition dino_geometry --deep &&
    final preflight --stage pretrain --condition dino_only &&
    final preflight --stage pretrain --condition geometry_only &&
    final preflight --stage supervised --condition scratch --deep
}
```

Use a fresh output root and the pinned GPU runtime. The following Bash function defaults to inspection. Each fine-tune starts a new optimizer and transfers only its own encoder. Every arm uses the same 13-class cross-entropy, 70-epoch fine-tune and XYZRGB pointwise inference. The separate evaluation command loads the earliest checkpoint with maximal full Area-5 validation `miou_13`.

```bash
four_arms() (
  set -eu
  mode=${1:---dry-run}
  case "$mode" in
    --dry-run) ;;
    --execute) check_inputs || return 1 ;;
    *) return 2 ;;
  esac
  for arm in scratch dino_only geometry_only dino_geometry; do
    run="$FINAL_OUTPUT_ROOT/dgcnn/$arm/seed0"
    init=()
    if [[ "$arm" != scratch ]]; then
      final pretrain --condition "$arm" --output "$run/pretrain" "$mode"
      init=(--encoder "$run/pretrain/model/encoder_last.pth")
    fi
    final supervised --condition "$arm" "${init[@]}" --output "$run/labels25" "$mode"
    final evaluate --condition "$arm" --checkpoint "$run/labels25/model/model_best.pth" \
      --output "$run/labels25/area5_benchmark" --confirm-benchmark "$mode"
  done
)
four_arms --dry-run
```

Run `check_inputs` for a standalone readiness check on prepared assets. When compute is authorized, `four_arms --execute` checks the inputs before launching the first job. Each `labels25/area5_benchmark/metrics.json` contains selected Area-5 performance. Read `area5_validation.jsonl` for the selection history and `updates.jsonl` for actual update and target counts. Seed 0 gives one paired comparison. Area 5 cannot also provide an independent test estimate. The same pretrained encoders can later serve labels100 with the matching source/teacher inventory, seed, condition and study, using the separate labels100 manifest and supervised directories.

## What is shared and what still differs

This integration shares source preparation, teacher caching, data membership and seals with main. Contracts record the integrated main revision as `base_main_sha`; the implementation commit is recorded separately. The final study retains its 1,024 points per block, 1,024 samples per epoch and full-room checkpoint selection. Main's full preset uses different sampling budgets and validation-block selection. Consequently these runs are not automatically compute-matched reproductions of main's baseline. The normal objective and its provisional scale/weight also remain final-study choices.

Area 5 still selects checkpoints and supplies the reported benchmark score. Describe results as selected Area-5 performance; do not claim an untouched test estimate. The final workflow currently supports Area 5, although the common manifest generator supports six folds. Final evaluation writes its own report schema; those reports cannot be passed directly to the imported common six-fold aggregator. Use the main workflow's validated reports for that aggregator.

The earlier [scientific audit](reviews/2026-11-10-scientific-validity.md) records the pre-integration protocol and its limitations. This document supersedes its private subset seed and fixed pretraining-room assumptions. No real common manifest was generated during this integration: the user must supply the generated manifest backed by the existing complete source/index receipts. Tests use synthetic receipts. No full experiment or real-data registration certification was performed.
