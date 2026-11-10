# Scientific validity review of the final cached pipeline

Split integration update: the researcher subsequently replaced the custom final manifests with Nick’s common main protocol. The split descriptions below record the audited pre-integration state; current behavior and migration are documented in [shared split setup](../final-common-split.md).

The reviewed implementation supports a controlled study of DINO and geometric pretraining under a fixed downstream schedule. It does not yet supply empirical evidence that either improves segmentation. The declared Area-5 result is selected on Area 5 itself, and must be reported with that qualification. This review preserves the declared splits, objectives, metrics and budgets.

Pass 1 inspected `mso/final` at `8263a4c`, its preserved sampler and models, and the external preprocessing source pinned to `2bcba889`. Synthetic checks establish implementation properties; they do not certify the real room/image registration or research results.

## Experiment matrix and interpretation

| Dimension | Declared configuration | Interpretation |
|---|---|---|
| Conditions | scratch, DINO only, geometry only, DINO plus geometry | Geometry-only and DINO-only controls separate the two pretraining objectives. |
| Backbone | DGCNN; optional PTv3 pair | Cross-backbone conclusions require actual PTv3 runs and its dependency checks. |
| Seeds | 0, 1, 2 | Report every seed and paired condition differences, including failures. |
| Pretraining rooms | 204 non-Area-5 rooms; separate Area-3 pilot uses 23 | Pilot and full-pretraining results have different data exposure. |
| Labeled rooms | 51 of 204 at labels25; all 204 at labels100 | The budget counts rooms, not annotated points or annotation time. |
| Schedule | 47 pretraining epochs; 70 supervised epochs; 1,024 samples per epoch; batch 8 | 6,016 scheduled pretraining updates and 8,960 supervised updates. Scratch has only the latter. |
| Selection and reporting | All 68 Area-5 rooms for both | This is a selected benchmark result, not an independent test estimate. |
| Metric | Global point confusion matrix, mean across all 13 class IoUs | Classes with absent union contribute zero; class means are not room means. |

The source of these settings is [study.json](../../configs/final/study.json), the [reference split validation](../../src/ditr_dgcnn/splits.py), and [runtime configuration](../../src/ditr_dgcnn/final.py). Fourfold fewer labeled rooms with the same sample budget means roughly fourfold more sampled blocks per labeled room. Actual room exposure also depends on integer sample allocation.

## Severity-ranked findings and decisions

1. High, verified methodological choice: [FullRoomEvaluator](../../src/ditr_dgcnn/final_hooks.py) evaluates Area 5 every supervised epoch and passes its mIoU to checkpoint selection. Both reference `val` and `test` are the same 68 rooms. For a numerical counterexample, two checkpoints can score 0.4 and 0.6 on selection data while both score 0.5 on an independent sample. Selecting and reporting 0.6 does not establish independent performance of 0.6. This illustrates possible optimism, not its magnitude in Pix2Point. Retain the explicit `area5_benchmark_after_selection` description. Any independent holdout would be a new researcher-approved protocol.

2. Medium, verified methodological choice: equal epochs and sampled blocks do not equalize total compute or valid supervision. DINO and geometry use different validity masks; entirely unsupervised batches are skipped. Combined pretraining can update on batches skipped by a single objective. [Trainer counters](../../src/ditr_dgcnn/trainer.py) record attempted/effective updates and valid target counts. Report these alongside elapsed time and preprocessing cost. The scratch comparison measures the complete benefit and cost of pretraining.

3. Medium, unresolved real-data evidence: source hashes prove identity and integrity, not physical camera registration. The pinned preprocessing uses raw metric XYZ, world-to-camera RT, depth divided by 512, invalid-depth rejection, original row IDs and bilinear feature sampling. Its tests establish analytical behavior. Before research runs, inspect representative real projection overlays, depth residuals, eligible-view coverage and target validity by room. Do not silently exclude rooms that lack teacher coverage; the reference reader rejects such shrinkage.

4. Medium, provisional settings: normal radius 0.15 m, neighborhood limits, loss weights and schedules are explicitly provisional. The combined loss sums independently masked means with weights 1 and 1. Loss magnitudes and gradient contributions need not match. Freeze these settings before examining Area-5 outcomes, or disclose subsequent tuning as additional selection.

5. Low, verified reporting distinction: diagnostic `Area_1/office_10` is absent from the 51 labeled rooms but present in the full pretraining pool. At labels100 it is labeled training data. Qualitative figures must state this exposure and cannot substitute for held-out evidence.

No label values enter the DINO or normal objective in the final path: pretraining removes `segment`; geometry estimation reads XYZ only. Source metadata and integrity checks still include label artifacts. This distinction matters when describing unlabeled pretraining.

## Relation to the primary method

[DINO in the Room](https://arxiv.org/html/2503.18944v2) distills frozen image features into a 3D student, then fine-tunes segmentation without inference images. Its Table 7 low-label study uses ScanNet reconstructions and MinkUNet; the S3DIS D-DITR result in Table 3 uses multi-dataset pretraining. Pix2Point's S3DIS room budgets, DGCNN student and normal objective therefore require their own evidence. Matching a percentage does not reproduce that benchmark.

Independent pass 2 also inspected the [pinned original assignment code](https://github.com/RWTHVision/ditr/blob/f66d1dadb82e97ded7750567a043e4783305b01c/pointcept/models/point_transformer_v3/utils.py): integer feature lookup and successive selected-camera overwrites differ from the cached pipeline's bilinear sampling and per-point view mean followed by normalization. The cached target operator is a declared methodological difference, not an exact reproduction of the original target construction.

## Executed evidence and minimum next steps

Current cache and split tests passed: 31 tests plus 49 subtests. Read-only exported preprocessing geometry, pipeline, teacher, room and cache tests passed: 37 tests plus 15 subtests after the isolated dependency target supplied torchvision. Pipeline tests use synthetic views and a controlled teacher; they do not execute the real DINO weights. An independent four-point confusion example produced four unit counts, accuracy 0.5 and mIoU13 of 2/39. Initial runtime dependency blockers were resolved in isolated dependency directories. The fresh reviewer independently passed the evaluation-settings regression. A subsequent invocation outside the sandbox passed all three selected tests: worker sampling reproducibility, resume RNG preservation and changed-source transfer rejection. Consolidated integration results are recorded in the implementation review receipt.

Round 2 fresh review accepted the three repairs within their tested scope. Evaluation now receives the same configured block size and seed as checkpoint selection. Resumed deterministic training isolates the extra worker-start seed draw from the restored sampler/model RNG; fresh-run behavior is unchanged. Encoder transfer rejects changed source identities for rooms shared by pretraining and supervised stages while permitting their legitimate membership differences. These repairs preserve the declared objectives, splits and metric definitions. They do not establish real-data performance or exact GPU reproducibility.

Before costly experiments, freeze the study and source/cache identities; certify representative real alignment and target coverage; verify the repaired synthetic execution path; and document the selected Area-5 estimand, room-based label budgets and compute accounting. Preserve all three seeds and negative results. No performance claim, full training run, or scientific policy change is justified by these synthetic checks alone.
