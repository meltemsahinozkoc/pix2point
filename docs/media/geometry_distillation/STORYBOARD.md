# Pix2Point | Geometry-guided segmentation
30 s silent insert for Team 48. The diagrams distinguish two training phases and the inference graph. No score or improvement is claimed.

## Storyboard (created before implementation)
| Time | Beat | Motion and scientific meaning |
| --- | --- | --- |
| 0–4 s | Two inputs | Reveal registered RGB room views and an XYZRGB point cloud. The camera/point association is geometry, not an image input to the student. |
| 4–13 s | Distill visual features | Frozen DINOv2-S produces patch features. Camera poses and depth relate visible 3D points to image patches; pool visible views into a fixed target. DGCNN and a learned projection produce student features. Compare corresponding valid points via cosine distance; updates do not touch the teacher. |
| 13–24 s | Add geometry during fine-tuning | Transfer the DGCNN encoder, not the distillation projection. Branch its shared point features to a 13-class semantic head and an auxiliary normal head. Semantic labels supply cross-entropy. Local PCA on training XYZ supplies unoriented normal targets; mask unreliable planes. Joint loss is cross-entropy + 0.2 × normal loss in the selected configuration. |
| 24–30 s | Predict semantic classes | Only XYZRGB, the fine-tuned DGCNN and semantic head remain. The colored cloud is a synthetic illustration of per-point class assignments, not a measured prediction. No teacher, normal target, or normal head at inference. |

## Sources and design
- [Team48 deck](https://docs.google.com/presentation/d/1JfjgkLNu78brvKt3rEJMuxWkXoaiTgSs/edit), slides 10–13. Scientific connections follow the supplied diagrams. All room imagery and geometry in this clip are generated from one synthetic room. No dataset points, photographs or inferred predictions are distributed.
- [Experiment design](../../surface-normal-finetuning.md), [parameter lock](../../../configs/final/surface_normal_finetuning.json), [cache / teacher alignment](../../cached_dgcnn_baseline.md).
- [Manim CE example gallery](https://docs.manim.community/en/stable/examples.html): simultaneous transformation, tracked spatial correspondence and progressive construction. [3Blue1Brown's visual-network source](https://github.com/3b1b/videos/blob/master/_2017/nn/part1.py): trace one active pathway, then reveal the next layer. New scene code uses Community Edition, not that repository's ManimGL runtime. Diagram colors are role codes, not data.
