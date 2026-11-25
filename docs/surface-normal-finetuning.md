# Surface-normal supervision during fine-tuning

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

The shared encoder, room manifests, and baseline fine-tuning on `main` already exist. The training-only entry point is `python -m ditr_dgcnn.surface_normal_finetuning`. It verifies the pinned release, prepares only the 51 labeled rooms, and runs both supervised arms from identical semantic weights. It has no validation loader and saves a fixed-last checkpoint for each arm, verifies strict semantic-only reload, and records point-ID and checkpoint digests. The PCA estimator and sign-invariant reduction are reused from the earlier study. The bounded CPU fixture passed. Final run settings, complete training preparation, and the separate held-out scoring step remain to be verified. No course-comparison results are available. [PCA estimator](../src/ditr_dgcnn/geometry.py) · [Loss](../src/ditr_dgcnn/objectives.py) · [Paired fine-tuning runner](../src/ditr_dgcnn/surface_normal_finetuning.py)

### Training-side checks and operator inputs

Use the project's prepared Python runtime. `release` verifies the clone's pinned ZIP without contacting a server. `check-room` verifies one released labeled room in temporary storage. `smoke` makes two synthetic rooms and performs one update per arm with the actual released encoder. Its settings and receipts are for the fixture.

```bash
python -m ditr_dgcnn.surface_normal_finetuning release
python -m ditr_dgcnn.surface_normal_finetuning smoke --device cpu --output "$FRESH_FIXTURE_OUTPUT"
```

For the eventual training run, the settings object must supply every field used by the runner. The `settings` object in a smoke receipt shows the format. Choose real values independently on the training side. The runner requires the reviewed settings SHA-256 for geometry, preflight and training.

| Settings | Meaning |
| --- | --- |
| `seed`, `epochs`, `checkpoint_rule` | Paired training seed, number of epochs, and `fixed_last` for a fixed endpoint. Epoch 70 is still a recommendation. |
| `samples_per_room`, `batch_size`, `points_per_block`, `block_size_m`, `voxel_size_m` | Matched sampling and update budget. Room labels and normal axes follow original point IDs. Sampling translates XYZ without rotating it. |
| `learning_rate`, `min_learning_rate`, `weight_decay`, `dropout` | Matched AdamW, cosine learning-rate schedule and semantic dropout. |
| `normal_loss_weight`, `normal_head_widths`, `normal_settings` | Explicit auxiliary weight, list of hidden widths (empty selects a linear head), and complete PCA settings. |

`prepare` writes release-verified arrays for the 51 labeled rooms. `geometry` uses only those arrays and the reviewed PCA settings. `preflight` verifies all source and normal arrays plus encoder compatibility. The `train` command requires `--execute`. Its completion receipt ties the two last checkpoints to the release, settings, actual training membership and sampled point IDs. Score Area 5 separately after both identities are fixed.

### Tensor dimensions for the figure

The pinned backbone takes `[B, 6, N]` XYZRGB with `k=20`. The three EdgeConv stages each reduce to 64 channels per point. Their 192-channel concatenation is projected to 1,024 channels and globally max-pooled. The repeated global feature and local features form `[B, 1216, N]`, reduced through 512 to a `[B, 256, N]` point embedding. The semantic head returns `[B, 13, N]`. The auxiliary head returns `[B, 3, N]` during normals-arm training only. Both heads use the same per-point embedding.

Keep `B` and `N` symbolic until the final sampler is reviewed. The pilot's `N=1024`, its particular batch size, 384-channel teacher projection, image-patch grid, and 42-room validation count belong to the pilot. The final two training arms use the released encoder weights and a 13-class head, with a separate three-component training target in the normals arm.

This experiment uses prepared S3DIS arrays, the released split and encoder, and PCA targets derived from training-room XYZ. Fresh distillation, dense DINO cache generation, and the optional PTv3 comparison belong to the earlier four-arm study, which is superseded for this course experiment and retained as historical work. [Earlier study and runbook](final-common-split.md) · [October baseline pilot](results/2026-10-22-distill-pilot/report/metrics.md)

## Literature and scope of the result

DINO in the Room established the setup of transferring 2D teacher features to a 3D encoder before downstream segmentation. Hadgi et al. add PCA-derived normal prediction in early DGCNN layers during **pretraining** and evaluate transfer to S3DIS. Section 7 and Table 3 report S3DIS IoU of 49.07 to 49.88 after supervised pretraining and 49.99 to 50.44 after contrastive pretraining with the auxiliary task. Their experiments motivate a geometric objective. Our literature review found no controlled comparison of the same normal loss in distillation versus fine-tuning for this setting. The proposed pair estimates the effect of adding supervision during adaptation from the released encoder. [DINO in the Room](https://arxiv.org/abs/2503.18944) · [Hadgi et al., ECCV 2024, section 7 and Table 3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/10031.pdf#page=12)
