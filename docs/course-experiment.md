# Course experiment: surface normals during fine-tuning

**Decision recorded November 25, 2026.** This is the current specification for the individual Pix2Point course experiment. The internal completion deadline is **December 2, 2026**. The experiment is approved in design and has no measured results yet.

## Research question

Does predicting local surface normals during supervised fine-tuning improve Area 5 semantic segmentation when a shared DINO-distilled DGCNN is trained with semantic labels from 25% of the S3DIS training pool?

An indoor wall and a tabletop can have similar colors but different local orientations. Normal prediction makes that signal explicit during adaptation to segmentation. Surface orientation alone cannot distinguish every class, so evaluate the effect on segmentation and inspect class-level changes.

## Paired design

| | Baseline | Normals arm |
| --- | --- | --- |
| Encoder initialization | Same released DINOv2-S-distilled DGCNN | Same released DINOv2-S-distilled DGCNN |
| Student inputs | XYZRGB | XYZRGB |
| Supervised objective | 13-class segmentation loss | Same segmentation loss plus a weighted, masked normal prediction loss |
| Parameters updated | Encoder and fresh segmentation head | Encoder, identical fresh segmentation head, and auxiliary normal head |
| Evaluation | XYZRGB to 13-class predictions | Discard the normal head. XYZRGB to 13-class predictions. |

Both arms use Nick's `distill/model/encoder_last.pth` and `splits/area5-label25-subset0.json` from the release. The encoder was distilled for 100 epochs on 199 aligned rooms from Areas 1, 2, 3, 4 and 6. The supervised manifest selects the same 51 of 204 training rooms for both arms. Subset seed 0 identifies membership and is distinct from the training seed. Pin the release rather than deriving another 25% split. [Release at `ebd052b`](https://github.com/meltemsahinozkoc/pix2point/tree/ebd052babce0b84ed0e787dbcd7179ebb1518499/checkpoints/s3dis-area5-distilled-v1)

For each paired training seed, match the semantic head initialization, room and point sampling, augmentations, optimizer, learning-rate schedule, and update budget. Normals are training targets calculated from neighborhoods in the original XYZ of only the labeled training rooms. Match targets to sampled point IDs and transform the axes consistently with spatial augmentation. Mask points with unreliable local planes. For valid points, average `1 - |cos(predicted normal, PCA normal)|`, since the two directions of an unoriented normal are equivalent. If a batch has no valid normals, the normal term contributes zero and semantic training proceeds. Record the target coverage and normal loss alongside the segmentation loss.

## Area 5 evaluation and decisions to lock

- All 68 Area 5 rooms are held out from training, development decisions, and checkpoint choice. The release lists Area 5 in both `val` and `test` for the team's earlier workflows. This experiment uses those rooms only for final evaluation after the protocol and checkpoint identities are fixed. Do not use the old launchers' Area 5 validation or best-checkpoint selection for this pair.
- Pool the point-level confusion matrix across the 68 rooms, count every original point once, and compute mIoU across the 13 semantic classes and per-class IoU. Report the within-seed mIoU difference in percentage points (normals minus baseline), the individual scores, and room/point coverage. These results will describe this split and label budget.
- The team's recommendation is to compare the epoch-70 last checkpoints. The final fixed checkpoint rule, update and sampling budget, normal loss weight, and exact normal-head settings are still to be recorded before Area 5 is scored. Use training-side smoke checks to set them. Start with paired seed 0 and add matched seeds if timing permits. Report which pairs finished by the deadline.

## Implementation status

The released encoder, room manifests, and baseline fine-tuning on `main` already exist. This branch also has the XYZ PCA estimator, target masks, sign-invariant loss and a normal head for the earlier pretraining study. The supervised normal head and loss, released-encoder provenance in the new paired path, and held-out-only Area 5 execution still require implementation and verification. A smoke should confirm identical starting encoders and semantic heads, correctly joined normal targets, finite loss and gradients, and semantic-only inference. Software checks are distinct from experimental results. [PCA estimator](../src/ditr_dgcnn/geometry.py) · [Loss](../src/ditr_dgcnn/objectives.py) · [Model](../src/ditr_dgcnn/model.py)

This experiment uses prepared S3DIS arrays, the released split and encoder, and PCA targets derived from training-room XYZ. Fresh distillation, dense DINO cache generation, and the optional PTv3 comparison belong to the earlier four-arm study, which is superseded for this course experiment and retained as historical work. [Earlier study and runbook](final-common-split.md) · [October baseline pilot](results/2026-10-22-distill-pilot/report/metrics.md)

## Literature and scope of the result

DINO in the Room established the setup of transferring 2D teacher features to a 3D encoder before downstream segmentation. Hadgi et al. add PCA-derived normal prediction in early DGCNN layers during **pretraining** and evaluate transfer to S3DIS. Section 7 and Table 3 report S3DIS IoU of 49.07 to 49.88 after supervised pretraining and 49.99 to 50.44 after contrastive pretraining with the auxiliary task. Their experiments motivate a geometric objective. Our literature review found no controlled comparison of the same normal loss in distillation versus fine-tuning for this setting. The proposed pair estimates the effect of adding supervision during adaptation from the released encoder. [DINO in the Room](https://arxiv.org/abs/2503.18944) · [Hadgi et al., ECCV 2024, section 7 and Table 3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/10031.pdf#page=12)
