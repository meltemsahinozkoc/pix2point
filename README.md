
# Pixels to Points (pix2point)
### Distilling 2D Foundation Representations into a Lightweight 3D Scene Model

11-785 Introduction to Deep Learning project at Carnegie Mellon University, Fall 2026

## Overview

Can pretrained 2D vision models help 3D neural networks learn with fewer labeled examples?

This project investigates transferring visual representations from a frozen DINOv2-S teacher into a lightweight Dynamic Graph CNN (DGCNN) student for indoor 3D semantic segmentation.

Inspired by *[DINO in the Room](https://arxiv.org/abs/2503.18944)*, our **minimum deliverable** is a simplified 2D-to-3D distillation reproduction using DGCNN, tested under limited 3D supervision. **Proposed extension (for team discussion on Oct 21):** test whether selecting consistent teacher observations across registered RGB views improves distillation compared with random-view selection.

## Implementation status (October 19, 2026)

The September 28 proposal was submitted. The earlier October 2, 7, and 16 internal checkpoints were **not verified as completed in the shared repository**; they have been replaced by a recovery schedule starting October 19. Local work and actual compute availability must be confirmed with each member. The **October 23 midterm** takes precedence over any new research extension.

## Methodology

Our submitted proposal specifies three stages:

**1. Supervised baseline**

Train a DGCNN from scratch on XYZ+RGB point clouds to predict 13 semantic classes.

**2. Feature-distillation pretraining**

- Extract dense visual features from registered RGB views using frozen DINOv2-S.
- Use registered camera/scene geometry to associate visible RGB features with corresponding 3D points; reject invalid correspondences, **average valid-view features as specified in the submitted proposal**, and cache teacher targets.
- Train a DGCNN student to align its point features with the teacher targets using masked cosine-similarity loss.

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

**Submitted-proposal minimum**, with the same DGCNN inputs/architecture and held-out Area 5:

| Model | Pretraining | 3D label budget |
|---|---|---|
| Scratch DGCNN | None | 25%, 100% |
| DINOv2-distilled DGCNN | Cached, averaged valid-view features | 25%, 100% |

Use the same labeled subsets and supervised protocol, a fixed unlabeled pretraining pool, and validation-based checkpoint selection; do not pretrain on validation or test scenes. If registered correspondence is infeasible, the submitted proposal's contingency is a supervised DGCNN with static-vs-dynamic neighborhood ablation.

**Primary metric:** Mean Intersection over Union (mIoU).

**Additional analysis:** Per-class IoU, feature visualizations, segmentation errors and training cost.

### Proposed extension (not yet adopted)

**Question:** When several RGB images observe one 3D point, can a consistency-selected DINOv2 feature provide a better training target than a randomly selected view?

- Keep the same registered S3DIS data, frozen DINOv2-S teacher, DGCNN student, and masked cosine distillation loss.
- For points with at least three valid views, select the view whose teacher feature has the highest average cosine agreement with the other views; retain a deterministic fallback for one or two views and mask points with no valid view.
- Only after the original baseline works, compare **averaged valid views (submitted proposal)**, **random valid view (reference comparison)**, and **consistency-selected view (proposed extension)** at **25% labeled rooms**, holding labeled splits and training protocol fixed.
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
| Meltem Sahin Ozkoc (`msahinoz`) | DGCNN/EdgeConv implementation and 3D feature visualization |
| Wooseok (Nick) Kim (`wooseokk`) | S3DIS preprocessing and RGB–3D correspondence |
| Minki Kim (`minkik`) | DINOv2 feature extraction and distillation loss |
| Sriram Srini (`srirams2`) | Training pipeline and quantitative evaluation |

These are **proposed responsibilities from the submitted September 28 proposal**, not claims of completed code or individual past contributions. Confirm ownership and bandwidth on October 21. Everyone participates in experimental analysis and report writing.

## Milestones

| Date (2026) | Status | Deliverable |
|---|---|---|
| Sep 28 | Submitted | Original project proposal; preserve as project history |
| Oct 19 (Mon) | Internal, proposed | Inventory any local work/compute blockers; confirm 4-way assignments and branch contributions |
| Oct 20 (Tue) | Internal, proposed | One-room S3DIS loader/visualization; independent DGCNN forward/backward and trainer sanity check; sample DINO feature extraction |
| Oct 21 (Wed) | Team meeting | Verify interfaces and correspondence demo; select final direction and assign remaining implementation/report work |
| Oct 22 (Thu) | Internal, proposed | Integrate and record first supervised DGCNN results, plots, and draft report; document any incomplete correspondence/distillation honestly |
| Oct 23 (Fri), 11:59 PM ET | **Course deadline** | Midterm report with actual baseline evidence, verified progress, failures, and next steps |
| Oct 26–Nov 6 | Internal, proposed | Complete reproducible scratch runs and valid-view teacher-target caching/distillation prototype; begin fine-tuning |
| Nov 9–20 | Internal, proposed | Finish 25%/100% scratch-vs-distilled comparison; if feasible, run agreed view-selection ablations and failure analysis |
| Dec 4, 6 PM ET | **Course deadline** | Five-minute video |
| Dec 5–6 | Course activity | Peer review and respond to questions |
| Dec 9, 11:59 PM ET | **Course deadline** | Final report |

## References

1. Wang et al. (2019). [Dynamic Graph CNN for Learning on Point Clouds](https://arxiv.org/abs/1801.07829).
2. Oquab et al. (2024). [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193).
3. Knaebel et al. (2026). [DINO in the Room](https://arxiv.org/abs/2503.18944).
4. Armeni et al. (2017). [Joint 2D-3D-Semantic Data for Indoor Scene Understanding](https://arxiv.org/abs/1702.01105).
