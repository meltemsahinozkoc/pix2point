# Surface-normal supervision during fine-tuning

The final experiment compares three fixed epoch-70 checkpoints on the 68 rooms of S3DIS Area 5. With 51 labeled training rooms and seed 0, scratch, distilled, and distilled with normal supervision reached 36.94%, 42.52%, and 42.68% mIoU.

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

## Area 5 evaluation

- All 68 Area 5 rooms are held out from training, development decisions, and checkpoint choice. The release lists Area 5 in both `val` and `test` for the team's earlier workflows. This experiment uses those rooms only for final evaluation after the protocol and checkpoint identities are fixed. Do not use the old launchers' Area 5 validation or best-checkpoint selection for this pair.
- Pool the point-level confusion matrix across the 68 rooms, count every original point once, and compute mIoU across the 13 semantic classes and per-class IoU. Report the within-seed mIoU difference in percentage points (normals minus baseline), the individual scores, and room/point coverage. The reported comparison uses one seed, split and label budget.
- The study used the last checkpoint at epoch 70 and one paired training seed, 0.

## Implementation status

Continuous, unoriented PCA normals are the approved auxiliary target for the primary pair. Both arms train on XYZRGB, update the shared-initialized encoder, and report semantic predictions after dropping the auxiliary head. Curvature remains a possible later study.

The preparation command verified all 51 room arrays against the release. A fixed, training-only check found reliable normals for 6,370 of 6,528 queried points (97.58%). The CUDA smoke used two optimizer updates per arm and matched the starting semantic logits. Synthetic CPU tests cover stop/resume parity, strict semantic reload, and exactly-once full-room coverage. The complete 51-room normal cache and Station 5 CPU preflight verified 47,220,248 valid targets out of 48,458,633 original points. All three runs finished. Each checkpoint scored 78,649,818 original labeled points.

[Paired trainer](../src/ditr_dgcnn/surface_normal_finetuning.py) | [PCA estimator](../src/ditr_dgcnn/geometry.py) | [Holdout scorer](../src/ditr_dgcnn/score_paired_finetuning.py)

### Training-side gates

Use the prepared Python environment. The commands below use `python -m ditr_dgcnn.surface_normal_finetuning` unless noted.

| Phase | Input, output and checks |
| --- | --- |
| `release` | Verify the pinned ZIP, encoder, 51 labeled training IDs, and the 68 held-out IDs from metadata. |
| `prepare --raw-root ... --output ...` | Prepare and verify source arrays for the 51 labeled training rooms. |
| `python -m ditr_dgcnn.audit_normal_neighborhoods --prepared ... --output ...` | Query 128 fixed original rows per labeled room using the existing PCA defaults. Writes aggregate and per-class coverage. |
| `geometry --prepared ... --settings ... --approved-settings-sha256 ... --output ...` | Build normal targets from training-room XYZ with independently approved settings. |
| `preflight --prepared ... --geometry ... --settings ... --approved-settings-sha256 ...` | Verify source arrays, geometry hashes and encoder compatibility. |
| `train --prepared ... --geometry ... --settings ... --approved-settings-sha256 ... --device cuda --output ... --execute` | Run the paired fine-tuning arms with a fixed schedule and a fresh output directory. |

The run stores digest-checked alternating snapshots at epoch boundaries and every 100 updates by default. It records model, optimizer, scheduler, RNG, partial epoch statistics and next sampler position. Use `--stop-after-updates` for a graceful pause and pass `--resume` with the same command, paths and settings to continue. Resume checks the device, code, data, cache and run identity. The pair's completion receipt names both strictly verified fixed-last checkpoints. A sudden interruption can replay the updates since the last committed snapshot. The CUDA path uses deterministic Torch operations with a cross-entropy value and gradient checked against the standard formulation.

### Final held-out scoring

For the primary pair alone, after independently approving the completed `receipt.json` SHA-256, the scorer can be invoked as `python -m ditr_dgcnn.score_paired_finetuning`. It requires `--paired-receipt`, `--approved-receipt-sha256`, `--prepared-area5`, `--device`, `--output`, and `--confirm-area5`. The input is a separately prepared Area 5 tree with room array identities matching the release. The scorer verifies the two arms and checkpoint bytes before reading rooms. It uses the shared XY fragmentation and coverage checks. Each fragment uses its XY center, the room's minimum Z, and RGB divided by 255. Short fragments are padded to support the 20-neighbor graph and trimmed to their original rows. Both arms score each original point once. The result includes the confusion matrix, 13-class mIoU, per-class IoU and the paired difference in percentage points.

### Tracking

The training runner writes local scalar `epochs.jsonl` logs. `python -m ditr_dgcnn.log_paired_finetuning --run ... --output ... --mode offline` exports those scalars to local W&B files for the `idl-team48/mso-final` Forge destination. The online path requires separate infrastructure approval, the confirmed HTTPS SDK origin and entity, authentication, and an existing accessible project. It takes a completed training receipt and publishes only allowlisted scalars and stable run metadata. The original run verified all 210 epoch records across the three arms.

### Sequential training and the scratch comparator

The locked seed-0 settings use 70 epochs, 20 blocks per labeled room per epoch, batch size 8, 1,024 points per block, and auxiliary weight 0.2. This is 1,020 blocks and 128 updates per epoch, or 8,960 updates per arm. Review the settings file and its SHA-256 during preflight. [Locked settings](../configs/final/surface_normal_finetuning.json)

The EC2 checkout needs the pinned release object from `origin/main` in addition to `mso/final`. Fetch `main` if the clone only contains the experiment branch. The training entry points also accept a byte-identical local release ZIP through `--bundle` before the subcommand.

The execution order is distilled baseline, distilled with normals, then scratch semantic-only, on one GPU. The scratch model starts with a randomly initialized encoder and the same seeded fresh semantic head as the primary pair. All three runs use the same room order, original point IDs, and per-epoch update budget. Scratch versus distilled baseline estimates the effect of the encoder initialization at a fixed training budget. The primary contrast remains distilled with normals versus distilled baseline.

```bash
# Run the bounded synthetic fixture first. Use cuda to check the EC2 device.
python -m ditr_dgcnn.finetuning_queue smoke --device cpu --output "$FRESH_FIXTURE_OUTPUT"

# After the full training-data preflight has passed on the run host.
python -m ditr_dgcnn.finetuning_queue train \
  --prepared "$TRAIN_ROOMS" --geometry "$NORMAL_CACHE" \
  --settings configs/final/surface_normal_finetuning.json \
  --approved-settings-sha256 "$APPROVED_SETTINGS_SHA256" \
  --device cuda --output "$QUEUE_DIR" --execute
```

Check `queue-state.json` and the individual arm snapshots for progress. If execution stops, add `--resume` to the same command. Scratch can start only after the paired receipt and both paired checkpoints verify. The queue uses separate outputs under `paired/baseline`, `paired/normals`, and `scratch`, and retains the original paired receipt under `paired/receipt.json`. The final `queue-receipt.json` binds both receipts and all three fixed-last checkpoints.

Approve the completed queue receipt's SHA-256 before final holdout scoring. The scorer verifies all three checkpoint identities before opening any room, and reports the original primary contrast alongside distilled baseline minus scratch.

```bash
python -m ditr_dgcnn.finetuning_queue score \
  --queue "$QUEUE_DIR" --approved-receipt-sha256 "$APPROVED_QUEUE_RECEIPT_SHA256" \
  --prepared-area5 "$SEALED_AREA5_ARRAYS" --device cuda \
  --output "$FRESH_SCORE_PATH" --confirm-area5
```

### Follow-up experiments

Use the same held-out protocol for the two follow-ups. From the repository root, with the training environment active, run `export PYTHONPATH="$PWD/src"` for the scripts below.

| Question | Entry points | Saved Area 5 mIoU |
| --- | --- | --- |
| How does the PCA neighbor cap affect the 51-room normals arm? | `scripts/run_normal_scale_ablation.py` | K16 42.44%, K32 42.68%, K64 42.56% |
| How does the K32 normals arm change with all 204 labeled training rooms? | `scripts/prepare_full_label_normals.py` and `scripts/run_full_label_normals.py` | 43.72%, with 35,700 updates versus 8,960 at 51 rooms |

The full-label comparison changes both label count and update count.

### Historical Area 5 result

An earlier cached DGCNN development run reported 44.65482% scratch and 44.23644% distilled mIoU on full-room Area 5. It used 162 training rooms, 42 separate validation rooms, and an encoder distilled on 18 Area 3 rooms. Those scores describe that development run. The release supplies the 199-room encoder and the new 51-room labeled split, used in the fixed-checkpoint comparison above. [Original run report](https://github.com/meltemsahinozkoc/pix2point/blob/61549c93147ade16d05cfe6a74d47d35dda501dc/docs/cached_dgcnn_baseline.md#recorded-results)

### Release lineage and earlier validation

The release receipt's distillation, dataset and runtime file hashes match the pinned code at `ebd052b`. Distillation reads only the 199 aligned training rooms and has `evaluate=False`; the encoder is saved after each epoch. The released weights record epoch 100. The split's `val` and `test` both list the same 68 Area 5 rooms, reflecting the earlier team workflow. The bundle contains the checkpoint, pipeline settings, and two split manifests. It contains no run log or decision record that could establish whether external Area 5 observations influenced run or release choices. The October 41-room fine-tuning pilot and 42-room validation fold give historical context for the separate 51/68 study.

### Tensor dimensions for the figure

The pinned backbone takes `[B, 6, N]` XYZRGB with `k=20`. The three EdgeConv stages each reduce to 64 channels per point. Their 192-channel concatenation is projected to 1,024 channels and globally max-pooled. The repeated global feature and local features form `[B, 1216, N]`, reduced through 512 to a `[B, 256, N]` point embedding. The semantic head returns `[B, 13, N]`. The auxiliary head returns `[B, 3, N]` during normals-arm training only. Both heads use the same per-point embedding.

Keep `B` and `N` symbolic until the final sampler is reviewed. The pilot's `N=1024`, its particular batch size, 384-channel teacher projection, image-patch grid, and 42-room validation count belong to the pilot. The final two training arms use the released encoder weights and a 13-class head, with a separate three-component training target in the normals arm.

This experiment uses prepared S3DIS arrays, the released split and encoder, and PCA targets derived from training-room XYZ. Fresh distillation, dense DINO cache generation, and the optional PTv3 comparison belong to the earlier four-arm study, which is superseded for this course experiment and retained as historical work. [Earlier study and runbook](final-common-split.md) · [October baseline pilot](results/2026-10-22-distill-pilot/report/metrics.md)

## Literature and scope of the result

DINO in the Room established the setup of transferring 2D teacher features to a 3D encoder before downstream segmentation. Hadgi et al. add PCA-derived normal prediction in early DGCNN layers during **pretraining** and evaluate transfer to S3DIS. Section 7 and Table 3 report S3DIS IoU of 49.07 to 49.88 after supervised pretraining and 49.99 to 50.44 after contrastive pretraining with the auxiliary task. Their experiments motivate a geometric objective. Our literature review found no controlled comparison of the same normal loss in distillation versus fine-tuning for this setting. The proposed pair estimates the effect of adding supervision during adaptation from the released encoder. [DINO in the Room](https://arxiv.org/abs/2503.18944) · [Hadgi et al., ECCV 2024, section 7 and Table 3](https://www.ecva.net/papers/eccv_2024/papers_ECCV/papers/10031.pdf#page=12)
