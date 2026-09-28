
# Pixels to Points (pix2point)
### Distilling 2D Foundation Representations into a Lightweight 3D Scene Model

11-785 Introduction to Deep Learning project at Carnegie Mellon University, Fall 2026

## Overview

Can pretrained 2D vision models help 3D neural networks learn with fewer labeled examples?

This project investigates transferring visual representations from a frozen DINOv2-S teacher into a lightweight Dynamic Graph CNN (DGCNN) student for indoor 3D semantic segmentation.

Inspired by *[DINO in the Room](https://arxiv.org/abs/2503.18944)*, we aim to reproduce a simplified 2D-to-3D feature-distillation pipeline and investigate its effectiveness under limited 3D supervision.

## Methodology

Our approach consists of three stages:

**1. Supervised baseline**

Train a DGCNN from scratch on XYZ+RGB point clouds to predict 13 semantic classes.

**2. Feature-distillation pretraining**

- Extract dense visual features from registered RGB views using frozen DINOv2-S.
- Associate 2D features with corresponding 3D points.
- Train a DGCNN student to align its point features with the projected teacher features using cosine-similarity loss.

**3. Semantic segmentation fine-tuning**

Replace the distillation projection head with a segmentation head and fine-tune the pretrained DGCNN using labeled point clouds.

At inference, the model operates on point clouds without requiring the 2D teacher.

## Dataset

**[Stanford 2D-3D-S / S3DIS](https://sdss.redivis.com/datasets/f304-a3vhsvcaf)**

Indoor scenes with registered RGB imagery, 3D geometry and semantic annotations across 13 classes.

Planned evaluation:
- Training: Areas 1–4 and 6, with separate validation rooms.
- Testing: Area 5.
- Label budgets: 25% and 100% of labeled training rooms.

## Experiments

Our primary comparison is between:

| Model | Pretraining | 3D label budget |
|---|---|---|
| DGCNN baseline | None | 25%, 100% |
| DINOv2-distilled DGCNN | 2D feature distillation | 25%, 100% |

**Primary metric:** Mean Intersection over Union (mIoU).

**Additional analysis:** Per-class IoU, feature visualizations, segmentation errors and training cost.

If time permits, we will investigate the effect of reducing the number of RGB views available during distillation.

## Visualization

A central goal is to understand and visually inspect the learning process:

- Interactive 3D point clouds and semantic labels.
- RGB-to-3D feature correspondence.
- DINOv2 teacher features projected onto 3D points.
- Student feature embeddings visualized using PCA.
- Semantic segmentation predictions and failure cases.

## Team

| Member | Primary responsibility |
|---|---|
| Meltem Sahin Ozkoc | DGCNN implementation and 3D visualizations |
| Wooseok (Nick) Kim | Dataset preprocessing and 2D–3D correspondence |
| Minki Kim | DINOv2 features and distillation |
| Sriram Srini | Training pipeline and evaluation |

All responsibilities are preliminary and may evolve during implementation.

## References

1. Wang et al. (2019). [Dynamic Graph CNN for Learning on Point Clouds](https://arxiv.org/abs/1801.07829).
2. Oquab et al. (2024). [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193).
3. Knaebel et al. (2026). [DINO in the Room](https://arxiv.org/abs/2503.18944).
4. Armeni et al. (2017). [Joint 2D-3D-Semantic Data for Indoor Scene Understanding](https://arxiv.org/abs/1702.01105).

## Status

Project proposal stage. Implementation and experimental results will be added as development progresses.
