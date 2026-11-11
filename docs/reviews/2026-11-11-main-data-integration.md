# Main data-pipeline integration, 2026-11-11

## Scope and source of truth

Merged main `9657eefc5915352d5476cdc20ef0ca28a6652594` into a branch based on remote mso/final `fc924eff7a2bb69881c18157e7261de8db19d828`. Main is an ancestor of the integration commit, not a copied placeholder implementation.

The shared `src/aligned_data/`, protocol generator, cache guard and launcher are unchanged from main. This includes source preparation, all registered areas, train-scoped teacher indexes, integrity-check reuse, batched teacher inference, CUDA projection and aggregation fallback. The existing upstream notebook change is included by the merge; no notebook experiment was run here.

Final-only geometry objectives, normal settings, sampling budgets, checkpoint-selection/evaluation definitions, deterministic sampling, diagnostic loader support and transfer/resume safeguards remain intact. The final preparation plan now identifies the integrated module/operations, and contracts record the merged main revision. Setup no longer requires a separate main checkout.

## Verification

- Final full CPU synthetic suite: **481 passed, 19 skipped, 149 subtests passed** in 65.62 seconds.
- Seven warnings are upstream temporary-config cleanup warnings, also present in the prior review.
- Python 3.11, torch 2.6.0+cu124 and pytest 9.1.1 were used with GPUs hidden. The pinned DITR source and the pre-existing alternate test dependencies were reused.
- The suite includes main's launcher dry-run/no-write tests and new final integration coverage for both all-Area and train-scoped indexes, both label budgets, sealed deep DINO preflight, teacher sampling, geometry-only membership without teacher access, and private-split rejection before pretrain/supervised/evaluate execution.
- `git diff --check`, Python compilation and Bash syntax checks passed.
- A separate read-only review found no blocking integration issues.

The suite was invoked with `CUDA_VISIBLE_DEVICES=`, absolute source/dependency paths in `PYTHONPATH`, the pinned checkout in `DITR_ROOT`, and the existing CPU test interpreter running `scripts/test_final.py -q tests`. That runner excludes real-data cases.

## Limits and preserved state

No real data preparation, restricted-data download, teacher/model download, GPU execution, full training or scientific experiment was performed. No live caches, checkpoints or run artifacts were changed. Production Python 3.11 / torch 2.4.1 GPU behavior and full real-data alignment remain unverified.

The original local checkout's uncommitted requirements.txt modification was left untouched. Work was done in an isolated branch/worktree.

Area 5 still supplies both checkpoint selection and reporting. The final study's different sampling budgets/objectives remain explicit in [the shared-data setup](../final-common-split.md).

A pre-existing diagnostic-only preflight limitation is unchanged: preflight checks Area-5 sources while diagnostic inference selects Area_1/office_10. The runtime loader still validates the diagnostic room's sealed source identity. This merge does not change diagnostic or scientific semantics.
