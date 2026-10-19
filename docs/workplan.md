# Group 48 | Project work plan (reset October 19, 2026)

### Status and deadline legend

- 🔴 **COURSE DEADLINE:** Required course submission.
- 🟡 **INTERNAL TARGET:** Proposed checkpoint, subject to team confirmation.
- 📌 **HISTORICAL:** Completed submission; not a future implementation deadline.

**October 19 reset:** The earlier October 2, 7, and 16 internal implementation checkpoints were **not verified as completed** in the shared GitHub repository. Do not treat them as delivered. Ask each member about local work first, then agree on realistic remaining tasks. This plan replaces those dates rather than backdating achievements.

**Research scope:** The submitted September 28 proposal is the minimum commitment: supervised DGCNN, frozen DINOv2-S feature targets averaged across valid registered RGB views, masked cosine-alignment pretraining, segmentation fine-tuning, and 25%/100% labeled-room comparisons on Stanford 2D-3D-S/S3DIS. A possible **view-consistent teacher-selection** experiment is a *separate proposal for October 21 discussion*, not yet a team decision. No extension results are needed at midterm.

**Shared experiment controls:** Train on S3DIS Areas 1–4 and 6, hold Area 5 out for testing, reserve validation rooms from the training areas, never use validation/test scenes in teacher pretraining, reuse labeled subsets and the unlabeled pretraining pool, and select checkpoints on validation data. Primary metric: Area-5 mIoU; secondary: per-class IoU, overall accuracy, training cost, and feature/error visualizations.

---

### 1. 📌 Project Proposal (submitted)
**September 28, 2026**

- Proposal: *Pixels to Points: Distilling 2D Visual Features into a Lightweight 3D Scene Model*.
- The PDF names all four authors and records the **planned** technical responsibilities below. Authorship and planned work do not establish which code or writing each individual has already completed.
- Original proposal: train a 13-class DGCNN baseline, implement averaged-view DINOv2-S feature distillation (384-dimensional teacher features), and compare 25%/100% labeled-room regimes.
- Original contingency: if registered RGB–3D correspondence is infeasible, complete a supervised DGCNN reproduction with static-versus-dynamic neighborhood comparison.

**Proposed role distribution from the submitted proposal (confirm on Oct 21):**

| Member | Primary workstream | Concrete near-term handoff |
|---|---|---|
| Meltem | DGCNN/EdgeConv implementation and 3D feature visualization | Minimal per-point forward/backward test and one point-cloud/EdgeConv visualization |
| Wooseok (Nick) | S3DIS preprocessing and RGB–3D correspondence | One annotated room with coordinates, valid-view mappings, and visibility check |
| Minki | DINOv2 feature extraction and distillation loss | DINOv2-S patch features, cache format, and a masked cosine-loss unit test |
| Sriram | Training pipeline and quantitative evaluation | Trainer, repeatable config, loss/metric logging, and small supervised baseline run |
| All | Experimental analysis and report writing | Brief methods/progress paragraph, results or blockers, and review of midterm draft |

**These are proposed tasks, not assertions about past work or availability.** Each person may modify/confirm them during the Oct 21 meeting.

---

### 2. 🟡 Reset and progress audit
**Monday, October 19**

| Owner (proposed) | Action |
|---|---|
| All | Share code or local status (including what is not started), obstacles, available hours, and a working branch or short plan |
| Meltem | Collect status against the submitted proposal, identify shared interfaces, and prepare a minimal DGCNN prototype |
| Nick | Confirm S3DIS file access and whether usable registered views, calibration/poses, and point IDs are available |
| Minki | Confirm pretrained teacher availability, feature resolution, runtime, and caching feasibility |
| Sriram | Confirm training environment, GPU availability, and when an initial baseline can run |
| All | Resolve expired compute allocation / available GPU before committing to larger runs |

**Exit:** A realistic assessment of what can be demonstrated before the midterm. Nothing is marked completed simply because it appears here.

---

### 3. 🟡 Independent minimum components
**Tuesday, October 20**

| Member | Minimum artifact to share |
|---|---|
| Meltem | DGCNN/EdgeConv forward and backward on a small synthetic or real sample, plus point visualization |
| Nick | S3DIS loader with one annotated room; verify at least a few image-to-point matches visually if source files support it |
| Minki | Frozen DINOv2-S output with documented preprocessing/tensor shapes; isolated masked cosine loss and teacher cache prototype |
| Sriram | Train/evaluate loop with segmentation cross-entropy, metric calculation, logs and checkpoints; first small training run if feasible |

**Interface agreement (minimal):** Fix point order/XYZ+RGB tensor shape, per-point feature dimensions, valid-view masks, teacher-target shape, label IDs, and config/checkpoint naming. Work independently if another component is blocked.

**Exit:** Share actual runnable artifacts or blockers. A local checkpoint is acceptable for review, but push code when feasible.

---

### 4. 🟡 Wednesday integration and research decision
**Wednesday, October 21 (team meeting)**

1. Demo the actual DGCNN forward/backward, annotated room and RGB–3D correspondence, DINO features, and training logs available at that point.
2. Confirm remaining owners, GPU access, and a specific data/feature interface; assign report sections.
3. Decide whether the **optional** extension merits implementation after the baseline: compare averaged valid-view teacher targets (submitted proposal), random valid-view selection (reference comparator), and feature-consistency-based selection (proposed method).
4. Freeze the **midterm** scope and explicitly identify any technical gaps. Ask the TA for help if correspondence remains unreliable.

**Exit:** A shared go/no-go decision on the optional extension and a realistic list of Friday evidence, not an expanded project.

---

### 5. 🔴 Midterm implementation, report and submission
**Thursday, October 22: final integration/draft. Friday, October 23, 11:59 PM ET: Canvas submission.**

| Member | Technical priority | Report contribution |
|---|---|---|
| Meltem | Supervised DGCNN sanity check; representative point-cloud, EdgeConv, or prediction visualization | Student architecture, implementation status, qualitative diagnostics |
| Nick | One-room dataset evidence, proposed splits and any *verified* RGB–3D correspondences/visibility masks | Data, split protocol, alignment method and obstacles |
| Minki | Frozen DINOv2-S feature demo, masking/loss test, teacher cache and distillation prototype if ready | Teacher, alignment objective, implementation progress |
| Sriram | Reproducible baseline loss/metrics, training curves and experimental configuration | Quantitative results, evaluation protocol, compute |
| All | Combine verified evidence and review | Challenges, limitations, fallback and post-midterm schedule |

**Midterm evidence priority:** (1) real supervised DGCNN run and metrics if achieved; (2) annotated one-room data/visualization; (3) checked teacher features/correspondence where feasible; (4) initial distillation only if ready. Include an honest status table for anything unfinished. Do **not** invent baseline results or claim correspondence has been validated without a demo.

**Recovery fallback:** If RGB–3D alignment remains blocked, prioritize supervised DGCNN and the submitted proposal's static-vs-dynamic neighborhood ablation; document the distillation blocker and next attempt.

---

### 6. 🟡 Complete core reproduction
**October 26 – November 6**

| Member | Expected work (proposed) |
|---|---|
| Meltem | Stabilize DGCNN architecture, feature extraction and qualitative visualizations |
| Nick | Fix point-to-view mappings and visibility masks; cache aligned data for training-only scenes |
| Minki | Cache frozen DINOv2-S teacher features; average valid views per original proposal; train masked-cosine distillation and save checkpoints |
| Sriram | Run reproducible scratch DGCNN at 25% and 100% labeled-room budgets, with common metrics and validation protocol |
| All | Integrate teacher-pretraining → student fine-tuning; check matched compute/protocol and resource use |

**Exit:** Scratch results at both budgets and at least one working distillation/fine-tuning run or a documented, TA-reviewed blocker.

---

### 7. 🟡 Complete comparisons and investigate extension
**November 9 – November 20**

**Minimum experiments from the submitted proposal:**

| Model | 25% labeled training rooms | 100% labeled training rooms |
|---|---|---|
| Scratch DGCNN | Required | Required |
| DINOv2-distilled DGCNN with averaged valid-view features | Required | Required |

**Only after core baseline works and the team approves an extension:**

- Compare averaged valid-view targets with a randomly selected valid view and a consistency-selected view, preferably first at 25% labels. With ≥3 views select the observation having the highest average cosine similarity to other valid teacher observations; specify simple behavior for 1–2 views and mask points with none.
- Control point coverage, source scenes, labeled subsets and training budget. Measure Area-5 mIoU, per-class IoU, runtime, and failure cases; report whether any method is consistently better.
- Stretch only: fewer RGB views, more seeds, or DINOv3-S versus DINOv2-S as mentioned in the original proposal. Do not add an entirely new backbone, VLM, world model, or dataset before the core experiments finish.

| Member | Expected work (proposed) |
|---|---|
| Meltem | Compare DGCNN features/segmentation visualizations; inspect view-selection and representation failure cases |
| Nick | Audit mapping precision and multi-view coverage; prepare reduced-view subset only if feasible |
| Minki | Run reference distillation and, if adopted, random/mean/consistency teacher-target variants |
| Sriram | Compare methods fairly with per-class IoU, mIoU, accuracy, runtime, curves and repeated seeds if feasible |
| All | Assess whether evidence supports a research contribution; draft analysis without promising a workshop acceptance |

**Exit:** Finished scratch-vs-distilled comparisons with reproducible plots and error analysis. Optional extension results are a bonus, not a prerequisite to finishing the course project.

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
