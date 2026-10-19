
# Pixels to Points (pix2point)
### Distilling 2D Foundation Representations into a Lightweight 3D Scene Model

11-785 Introduction to Deep Learning project at Carnegie Mellon University, Fall 2026

## Overview

Can pretrained 2D vision models help 3D neural networks learn with fewer labeled examples?

This project investigates transferring visual representations from a frozen DINOv2-S teacher into a lightweight Dynamic Graph CNN (DGCNN) student for indoor 3D semantic segmentation.

Inspired by *[DINO in the Room](https://arxiv.org/abs/2503.18944)*, our **minimum deliverable** is a simplified 2D-to-3D distillation reproduction using DGCNN, tested under limited 3D supervision. **Proposed extension (for team discussion on Oct 21):** test whether selecting consistent teacher observations across registered RGB views improves distillation compared with random-view selection.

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

### Proposed extension (not yet adopted)

**Question:** When several RGB images observe one 3D point, can a consistency-selected DINOv2 feature provide a better training target than a randomly selected view?

- Keep the same registered S3DIS data, frozen DINOv2-S teacher, DGCNN student, and masked cosine distillation loss.
- For points with at least three valid views, select the view whose teacher feature has the highest average cosine agreement with the other views; retain a deterministic fallback for one or two views and mask points with no valid view.
- After the baseline works, compare **random view**, **mean-pooled features**, and **consistency-selected view** at **25% labeled rooms**, holding labeled splits and training protocol fixed.
- Report Area-5 mIoU, per-class IoU, visibility/coverage, and failure cases. Reduced-view robustness and 100%-label extension are optional.

This is a **hypothesis to test, not a claimed novel principle or guaranteed improvement**. If time or correspondence quality prevents these ablations, submit the original reproduction and label-efficiency experiments.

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
| Meltem Sahin Ozkoc (`msahinoz`) | DGCNN/EdgeConv implementation, intermediate feature extraction, and 3D visual debugging |
| Wooseok (Nick) Kim (`wooseokk`) | S3DIS preprocessing, dataset management, and 2D–3D correspondence |
| Minki Kim (`minkik`) | DINOv2 teacher, feature distillation, and distilled-model training |
| Sriram Srini (`srirams2`) | Common training infrastructure, scratch baselines, and quantitative evaluation |

All responsibilities are preliminary and may evolve during implementation.

## Milestones

| Deadline | Deliverable |
|---|---|
| Sep 28 | Project proposal |
| Oct 7 (internal) | Supervised DGCNN sanity check and verified 2D–3D correspondence on one room |
| Oct 16 (internal) | Initial integrated baseline and distillation prototype |
| Oct 23 | Midterm report with baseline results and preliminary distillation progress |
| Nov 6 (internal) | Main training runs and preliminary model comparison |
| Nov 20 (internal) | Complete core experiments, visualizations, and error analysis |
| Dec 4, 6 PM ET | Five-minute video presentation |
| Dec 5–6 | Peer-review weekend |
| Dec 9 | Final report |

## References

1. Wang et al. (2019). [Dynamic Graph CNN for Learning on Point Clouds](https://arxiv.org/abs/1801.07829).
2. Oquab et al. (2024). [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193).
3. Knaebel et al. (2026). [DINO in the Room](https://arxiv.org/abs/2503.18944).
4. Armeni et al. (2017). [Joint 2D-3D-Semantic Data for Indoor Scene Understanding](https://arxiv.org/abs/1702.01105).
