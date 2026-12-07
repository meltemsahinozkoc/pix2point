# Pix2Point

Does predicting surface normals during fine-tuning help a DGCNN segment indoor point clouds? We fine-tuned a DINOv2-S-distilled encoder on the same 51 labeled S3DIS rooms with and without a normal-prediction loss. A third DGCNN trained from scratch. All three models used XYZRGB alone at inference.

## Results

| Model | Area 5 mIoU |
| --- | ---: |
| Scratch DGCNN | 36.94% |
| Distilled DGCNN | 42.52% |
| Distilled DGCNN with normal supervision | 42.68% |

Each model used seed 0 and its fixed epoch-70 checkpoint. The scorer pooled predictions across all 68 held-out rooms. Normal supervision improved mIoU by 0.16 percentage points in this run.

## Reproduce the experiment

Use the [fine-tuning and scoring instructions](docs/surface-normal-finetuning.md) for the released encoder, room split, settings and commands. The [S3DIS setup](docs/cached_dgcnn_baseline.md#full-s3dis-protocol) covers dataset access and the pinned training environment.

| Location | Contents |
| --- | --- |
| `src/aligned_data/`, `src/ditr_dgcnn/` | Dataset preparation, training, checkpoint verification and scoring |
| `configs/`, `scripts/` | Experiment settings and commands, including PCA neighborhood and full-label follow-ups |
| `tests/` | Data, model, training and scoring checks |
| `docs/`, `configs_exp/`, `notebooks/` | Protocols, earlier pilot settings, figures and dataset exploration |

The [midterm pilot](docs/midterm_overview.md) and [earlier four-arm study](docs/final-common-split.md) use different training and evaluation protocols.
