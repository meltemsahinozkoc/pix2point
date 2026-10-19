### Deadline legend

- 🔴 **COURSE DEADLINE:** Official submission or required course activity.
- 🟡 **INTERNAL CHECKPOINT:** Proposed team milestone. Complete the specified work before the next official deadline.

---

### Proposed direction for Wednesday, October 21 (discussion draft)

**Keep the original plan as the minimum deliverable.** Meltem proposes testing *view-consistent teacher selection* in the DINOv2-to-DGCNN pipeline: choose a valid RGB view whose DINOv2 feature agrees most with the other views of the same 3D point. Compare to random-view selection and mean pooling. The hypothesis and publication potential remain unproven; agreement is a proxy for reliability, not ground-truth correctness.

**Before the meeting (async):** Each member shares a branch or concise idea, current local progress/pushes, blockers (especially registered data/correspondence and compute), and realistic availability. Use the meeting to choose one scope and confirm ownership.

**Midterm first (Fri, Oct 23):** Prioritize a real DGCNN training/evaluation baseline, an annotated room visualization, verified image-to-point correspondence, and preliminary DINO extraction/distillation if feasible. Report real results and blockers. No extension results are required by Friday.

**If the team approves the extension after baseline feasibility:** Nick validates per-point multi-view correspondences; Minki builds per-view feature caching and simple target-selection rules; Meltem checks DGCNN integration and visual failure cases; Sriram runs controlled comparisons/metrics. These are *suggested* roles, not new commitments.

**Fallback:** Retain the original scratch-vs-distilled DGCNN experiments at 25% and 100% labeled rooms. Do not expand to VLMs, world models, new 3D backbones, or larger datasets before these work.

---

### 1. 🔴 Project Proposal
**September 28, 2026, 11:59 PM ET**

| Member | Contributions |
|---|---|
| All | Initial brainstorming, literature exploration, research direction, methodology discussions, and collaborative review. |
| Meltem | Co-developed the annotated outline with Nick and wrote the initial LaTeX proposal draft. |
| Nick | Co-developed the annotated outline with Meltem, including methodology and experimental scope. |
| Minki | Contributed to ideation, technical discussions, literature review, and methodology refinement. |
| Sriram | Contributed to ideation, technical discussions, literature review, and experimental planning. |
| All | Collaboratively reviewed and edited the proposal in Overleaf before submission. |

**Deliverable:** Submit the project proposal through Canvas.

---

### 2. 🟡 Initial Setup and Interface Agreement
**October 2, 2026**

Each member should begin independently using synthetic data or small samples. No one should need to wait for another member's completed implementation.

| Member | Tasks and expected deliverables |
|---|---|
| Meltem | Study DGCNN and EdgeConv. Implement an initial encoder with accessible intermediate features. Create a point-cloud visualization notebook using synthetic or sample data. |
| Nick | Investigate S3DIS modalities, inspect camera metadata, load one annotated room, and propose training/validation splits and a consistent point-indexing convention. |
| Minki | Load DINOv2-S, extract patch-level features from sample RGB images, and document preprocessing, output shapes, patch resolution, and GPU requirements. |
| Sriram | Set up the PyTorch trainer, configuration system, logging, checkpointing, and reproducibility settings. Implement and unit-test segmentation metrics. |

**Team agreement:** Freeze the initial interfaces for point-cloud inputs, encoder outputs, teacher targets, validity masks, and training configurations.

**Exit criteria:** All four components run independently, their interfaces are documented, and every member has committed initial code.

---

### 3. 🟡 Feasibility Checkpoint
**October 7, 2026**

Our first critical technical checkpoint. Demonstrate that the supervised model and the proposed feature-transfer pipeline are feasible.

| Member | Tasks and expected deliverables |
|---|---|
| Meltem | Implement and test EdgeConv and the DGCNN forward/backward pass. Visualize k-nearest-neighbor relationships and intermediate features. |
| Nick | Freeze the training, validation, and test split definitions, including the 25% labeled subset. Demonstrate valid RGB-to-3D correspondence on a small sample, including visibility checks. |
| Minki | Implement teacher-feature caching, feature aggregation, and masked cosine-alignment loss. Test with synthetic correspondences before integrating real data. |
| Sriram | Integrate the DGCNN encoder into the training pipeline. Run a supervised training sanity check and verify gradients, loss, checkpointing, and evaluation. |

**Required demonstrations:**

1. An annotated S3DIS room in an interactive viewer.
2. A working DGCNN forward/backward pass.
3. A small supervised training run.
4. Visually verified RGB-to-3D correspondence and projected DINOv2 features on a sample of points.

**Decision:** If correspondence is unreliable, restrict the initial pipeline to one room and seek TA guidance before scaling.

---

### 4. 🟡 Integrated Prototype
**October 16, 2026**

Integrate the independently developed components into a working small-scale pipeline.

| Member | Tasks and expected deliverables |
|---|---|
| Meltem | Finalize the initial DGCNN encoder, segmentation head, and intermediate-feature interface. Integrate the encoder with the visualization notebook. |
| Nick | Finalize the initial dataset loader and preprocessing. Produce verified correspondence files, visibility masks, and stable point indices for a manageable training subset. |
| Minki | Integrate cached DINOv2 features with the DGCNN projection head. Verify gradient flow and complete the first small-scale distillation run. |
| Sriram | Complete the first reproducible supervised baseline run. Integrate the distillation training mode into the common trainer and establish consistent experiment configurations. |

**Required demonstrations:**

- Initial supervised DGCNN metrics and training curves.
- Verified teacher features mapped onto a point cloud.
- Initial distillation loss curve and checkpoint.
- A working route from pretrained encoder to supervised fine-tuning.

**Go/no-go decision:** If distillation is still infeasible, consult the TA about the static-versus-dynamic DGCNN reproduction fallback before the midterm.

---

### 5. 🔴 Midterm Report
**October 23, 2026, 11:59 PM ET**

🟡 **Internal draft deadline: October 20**

The midterm must demonstrate the implemented baseline, initial results, technical progress, challenges, and a clear completion plan.

| Member | Technical deliverables | Report responsibility |
|---|---|---|
| Meltem | Validated DGCNN architecture and initial neighborhood, feature, and segmentation visualizations. | Model architecture, implementation, and visual diagnostics. |
| Nick | Documented data pipeline, split definitions, correspondence quality, and alignment challenges. | Dataset, preprocessing, and 2D-to-3D correspondence. |
| Minki | Working teacher-feature extraction and initial distillation implementation, with preliminary results where feasible. | DINOv2 teacher, distillation objective, and feature alignment. |
| Sriram | Initial quantitative baseline results, training/validation curves, and reproducible experiment configurations. | Experimental setup, baseline reproduction, metrics, and initial results. |
| All | Review the complete report, interpret the initial findings, and agree on the remaining experiments. | Collaborative editing and final submission. |

**Minimum evidence:**

- Implemented supervised DGCNN baseline with initial quantitative results.
- Documented dataset and evaluation protocol.
- Visual evidence of 2D-to-3D correspondence, if verified.
- Distillation prototype or clearly documented progress and blockers.
- Training/validation plots and a concrete plan for the final experiments.

**Submission:** Midterm report through Canvas.

---

### 6. 🟡 Main Training Experiments
**November 6, 2026**

The goal is to establish reproducible scratch baselines and complete distillation pretraining.

| Member | Tasks and expected deliverables |
|---|---|
| Meltem | Validate the integrated DGCNN architecture. Begin comparing intermediate features from scratch and pretrained encoders using a fixed visualization scene. Investigate model-related failures. |
| Nick | Complete teacher-target preprocessing for the fixed training pool. Audit correspondence quality, validity masks, and feature coverage. Support Minki with alignment issues. |
| Minki | Complete DINOv2-to-DGCNN pretraining. Save pretrained encoder checkpoints, loss curves, and feature-alignment diagnostics. Begin distilled-model fine-tuning using the common trainer. |
| Sriram | Complete scratch DGCNN training at both 25% and 100% labeled-room budgets. Validate experiment tracking, model selection, metrics, and computational-cost recording. |

**Experimental controls:**

- Identical DGCNN architecture and point inputs.
- Identical labeled subsets within each annotation budget.
- Fixed unlabeled pretraining pool.
- Consistent supervised training and validation protocol.
- No validation or test scenes in pretraining.

**Exit criteria:** Both scratch baseline conditions are complete, the pretrained encoder is available, and at least one distilled fine-tuning run is underway.

---

### 7. 🟡 Experimental Completion and Analysis
**November 20, 2026**

Complete the four required experimental conditions before investing in optional extensions.

| Member | Tasks and expected deliverables |
|---|---|
| Meltem | Complete comparative visualizations: projected teacher features, scratch/distilled student embeddings, segmentation predictions, and representative errors. Investigate what the features reveal about learned representations. |
| Nick | Audit correspondence coverage and dataset consistency. Investigate alignment-related failure cases. Prepare a reduced-view dataset variant if an optional ablation is feasible. |
| Minki | Complete distilled-model fine-tuning at both annotation budgets. Analyze convergence, alignment, and transfer effectiveness. Run one optional teacher/view ablation only if the core experiments are finished. |
| Sriram | Consolidate results from all four conditions. Produce mIoU and per-class IoU tables, learning curves, training-cost summaries, and quantitative comparisons. |
| All | Jointly interpret results, identify representative failure cases, and decide whether additional experiments are warranted. |

**Required experiment matrix:**

| Model | 25% labeled rooms | 100% labeled rooms |
|---|---|---|
| Scratch DGCNN | Required | Required |
| DINOv2-distilled DGCNN | Required | Required |

**Minimum analysis:**

- Overall mIoU and per-class IoU.
- Training and validation behavior.
- Computational cost.
- Comparative feature visualizations on identical scenes.
- At least one meaningful failure-case analysis.
- Sensitivity to labeled-data availability.

**Proposed extension (only if the team approves and baseline runs finish):** Compare random-view, mean-pooled, and consistency-selected DINO targets, starting at 25% labeled rooms under identical train/validation/test splits. Report point/view coverage and failure cases. Reduced-view experiments, extra seeds, and DINOv3-S remain optional after that.

---

### 8. 🔴 Video Presentation
**December 4, 2026, 6:00 PM ET**

🟡 **Internal milestones:** November 27 storyboard; December 2 completed video draft.

The video is limited to five minutes and should prioritize the scientific question, experimental evidence, visual demonstrations, and conclusions.

| Member | Tasks and expected deliverables |
|---|---|
| Meltem | Lead the visual narrative. Prepare the architecture diagram, point-cloud demonstrations, feature visualizations, and qualitative model comparisons. |
| Nick | Prepare the dataset/correspondence demonstrations and coordinate video assembly, editing, and final export. |
| Minki | Prepare the teacher–student distillation explanation, feature-alignment diagrams, and principal pretraining findings. |
| Sriram | Prepare quantitative results, comparison plots, training-cost summary, and the principal experimental conclusions. |
| All | Agree on the storyboard, review the script, rehearse, verify reported results, and approve the completed video. |

**Suggested five-minute structure:**

| Segment | Duration |
|---|---:|
| Problem and research question | 40 seconds |
| Dataset and 2D-to-3D correspondence | 45 seconds |
| Student architecture and distillation | 75 seconds |
| Experiments and quantitative results | 90 seconds |
| Visual analysis, limitations, and conclusions | 50 seconds |
| **Total** | **5 minutes** |

**Submission:** Video through the course Google Form. An updated report may also be submitted.

---

### 9. 🔴 Peer-Review Weekend
**December 5–6, 2026**

**All peer questions must be answered by December 6, 11:59 PM ET.**

| Member | Tasks and expected deliverables |
|---|---|
| Meltem | Complete assigned reviews and address questions about DGCNN, learned representations, and visual analysis. |
| Nick | Complete assigned reviews and address questions about the dataset, preprocessing, and 2D-to-3D correspondence. |
| Minki | Complete assigned reviews and address questions about teacher features, distillation, and extensions. |
| Sriram | Complete assigned reviews, track incoming Piazza questions, and address questions about the experiments and evaluation. |
| All | Ensure every question on the project's Piazza thread receives a clear response before the deadline. |

Each member is individually responsible for completing assigned peer reviews.

---

### 10. 🔴 Final Report
**December 9, 2026, 11:59 PM ET**

🟡 **Internal milestones:** November 30 complete first draft; December 7 final team review.

| Member | Writing and final deliverables |
|---|---|
| Meltem | Model architecture, EdgeConv implementation, visualization methodology, comparative feature analysis, and qualitative-results figures. |
| Nick | Dataset, preprocessing, correspondence methodology, data-quality analysis, limitations, and coordination of the final Overleaf document. |
| Minki | DINOv2 teacher, distillation formulation, pretraining experiments, distilled-model results, and any completed teacher/view ablations. |
| Sriram | Experimental protocol, baseline results, quantitative comparisons, learning curves, evaluation tables, computational costs, and reproducibility details. |
| All | Collaboratively develop the introduction, related work, discussion, conclusions, and future directions. Review the complete report, verify claims and citations, document individual contributions, and approve the final submission. |

**Final evidence checklist:**

- Reproducible supervised DGCNN baseline.
- Documented D-DITR-inspired distillation implementation.
- Controlled comparison across both annotation budgets.
- Training/validation curves, mIoU, and per-class results.
- Error and failure-case analysis.
- Sensitivity or ablation analysis.
- Clearly labeled 3D and learned-feature visualizations.
- Reproducibility instructions, GitHub contributions, and limitations.

**Submission:** Final report through Canvas. Optional teammate contribution forms are also due.
