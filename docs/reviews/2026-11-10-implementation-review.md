# Cached pipeline implementation review

Split integration update: the researcher subsequently replaced the custom final manifests with Nick’s common main protocol. The split descriptions below record the audited pre-integration state; current behavior and migration are documented in [shared split setup](../final-common-split.md).

Reviewed `mso/final` at `8263a4c` in isolated branch `review/final-cached-pipeline`. Local `main` (`b3034f8`), remote main (`61549c9`), and `perf/cache-throughput` (`9657eef`) were inspected read-only. The original worktree's requirements.txt edit was preserved. Two review-repair rounds were used: independent spec/engineering/science review and reproduction, followed by fresh review and verification. Two scientific audit passes are recorded in the [scientific validity matrix](2026-11-10-scientific-validity.md).

## Verified defects repaired

| Severity | Location | Independent failure and expected behavior | Repair |
|---|---|---|---|
| P2 | `src/ditr_dgcnn/trainer.py:28` | Restoring epoch-boundary RNG then restarting workers changes shuffle order and subsequent model RNG compared with uninterrupted persistent workers. A 12-item DataLoader regression fails before the fix. Both must match. | Isolate the extra worker base-seed draw on resumed deterministic datasets; preserve fresh-run sampling. |
| P2 | `src/ditr_dgcnn/checkpoint.py:103` | Otherwise matching encoder contracts accept a changed source identity for an overlapping training room. The regression expects rejection while allowing different nonoverlapping pretraining/validation inventories. | Compare source identities for common rooms before transfer. |
| P2 | `src/ditr_dgcnn/final.py:103` | A custom study selects checkpoints with 0.75 m fragments but reports with the default 1.5 m fragments. An independent actual-dataset boundary reproduction and regression prove the mismatch. | Forward study block size and the selection seed to reporting/diagnostic evaluation. Default study behavior is unchanged. |

All three defects were reproduced before repair. No split, objective, update budget, ground truth or metric was changed. No performance claim is made.

## Execution trace and scope

The cached launcher uses preprocessing pinned at `2bcba889`, rather than the separate legacy distillation scripts. Raw annotation rows become stable source arrays. Registered camera RT transforms raw metric XYZ into camera coordinates; depth is scaled by 512 and invalid depths excluded. Visible original IDs index bilinearly sampled frozen DINOv2-S maps; view means are normalized and stored as float16. Metadata, artifact hashes, masks and point IDs bind teacher rows to source rows.

The cached dataset voxel/block samples source IDs and gathers teacher and geometry targets with the same IDs. The final pretraining path drops segmentation labels. Independent masks reduce cosine and unoriented normal losses; empty-supervision steps skip optimizer/scheduler and BatchNorm updates. Encoder transfer checks architecture/tensors and preserves the fresh head. Supervised checkpoints use full-room Area-5 selection. Evaluation proves original-point coverage and accumulates a global confusion matrix before computing 13-class IoU.

The throughput branch adds CUDA projection, batched teacher execution, device aggregation and scoped validation memoization. These are not on the audited final branch or its pinned preprocessing path; no throughput changes were imported. CUDA equivalence remains unverified here.

Rejected concern: evaluation leaves the model in eval mode, but pinned upstream Trainer restores train mode each epoch. No fix was needed.

## Verification

CPU synthetic runner uses unchanged DITR source at `f66d1da`, Python 3.11 and installed torch 2.6.0, with missing test dependencies in temporary directories. This is explicitly an alternate synthetic stack, not certification of the required torch 2.4.1 production environment. Initial collection failed without Pointcept and its dependencies. Sandbox worker tests encountered `torch_shm_manager: Operation not permitted`; the complete suite was then run outside the sandbox.

The complete run produced 231 passes, 9 skips, and 67 passing subtests, plus one subprocess import failure caused by missing absolute source PYTHONPATH in the test invocation. That single check passed with the corrected invocation: 232 passing tests across the complete run and corrected rerun. Focused trainer/final/transfer checks passed 35 tests with one optional PTv3 skip. Fresh review independently passed all four relevant repair/worker tests. The skips include real-data/GPU or optional-dependency checks. Upstream temporary-config cleanup warnings were observed; no tests were weakened.

Pinned preprocessing analytical geometry, synthetic teacher pipeline, room and cache checks: 37 passed and 15 subtests passed. Independent confusion arithmetic: four unit counts, accuracy 0.5, mIoU13=2/39. Existing four-condition synthetic integration exercises losses/backpropagation, encoder transfer, supervised steps and evaluation without full training.

Reproduce the main suite with the prepared test dependencies:

```bash
PYTHONPATH=/tmp/pix2point-review/src:/tmp/pix2point-review-logging:/tmp/pix2point-review-deps \
DITR_ROOT=/tmp/pix2point-ditr-review \
/home/mso/miniconda3/envs/p2p/bin/python scripts/test_final.py -q tests
```

## Remaining limits

Real all-area cache coverage, physical camera alignment, DINO inference with real weights, GPU numerical behavior, compiled PTv3 dependencies, and full training were not certified. Source identities rely on recorded metadata; production preflight should perform deep verification. No concurrent mutation of cached files is supported. The resume regression proves epoch-boundary loader/model RNG behavior, not bitwise GPU training determinism. Legacy nondeterministic dataset resume is outside that guarantee.

Verified within scope. Before experiments, use the scientific report's minimum steps, including explicit disclosure that Area 5 is used for selection and reporting.
