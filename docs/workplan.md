# Pixels to Points workplan

## Current individual course experiment

Meltem's final experiment compares segmentation-only fine-tuning with fine-tuning that also predicts PCA normals, starting both arms from the shared DINO-distilled DGCNN. The internal completion deadline is December 2, 2026. See the [current experiment specification](surface-normal-finetuning.md) for the paired design, Area 5 holdout, implementation status, and remaining decisions.

## Midterm project direction

- The midterm submission covers the shared baseline: **DGCNN with DINOv2 feature distillation, followed by supervised fine-tuning and evaluation**.
- Improvements are not required for the midterm. A scratch-only DGCNN does not replace the agreed distilled baseline.
- Individual research questions will be defined after the midterm, informed by the baseline and its observed limitations.
- The deadline table records course submissions and activities.

See the [midterm overview](midterm_overview.md) for the baseline architecture, losses, data protocol, and reproduction records.

## Course deadlines

Dates and submission routes are retained from the supplied team workplan. A listed deadline or assigned task is not evidence of completion.

| Deliverable | Course deadline (Eastern Time) | Submission or activity |
|---|---|---|
| Project proposal | September 28, 2026, 11:59 PM | Canvas |
| Midterm report, 4–5 pages | October 23, 2026, 11:59 PM | Canvas |
| Five-minute video presentation | December 4, 2026, 6:00 PM | Course Google Form |
| Peer-review weekend | December 5–6, 2026 | Complete assigned reviews and answer project questions |
| Peer-review responses | December 6, 2026, 11:59 PM | Respond to all questions on the project's Piazza thread |
| Final report | December 9, 2026, 11:59 PM | Canvas; optional teammate contribution forms also due |

## Midterm tasks and ownership

**Deliverable:** A 4–5-page report explaining the implemented baseline and presenting evidence from the team's own work. Report partial progress honestly if any stage remains incomplete.

| Owner | Technical tasks | Report contribution and evidence |
|---|---|---|
| Meltem | Implement/check the DGCNN encoder, teacher-space projection head, and segmentation head; verify tensor shapes and gradients; prepare a prediction visualization | Actual architecture, inputs/outputs, implementation details, and visual diagnostics |
| Nick | Prepare a manageable real-data subset and disjoint room splits; preserve point IDs; verify camera geometry, visibility, and RGB-to-3D correspondence | Dataset and preprocessing, room/view lists, a checked correspondence example, and match coverage |
| Minki | Extract frozen DINOv2-S features; build/cache valid teacher targets with Nick; implement masked cosine alignment; support distillation training | Teacher specification, target construction, distillation loss, run evidence, and unresolved alignment/training issues |
| Sriram | Update README and workplan on main; integrate distillation and fine-tuning into the trainer; save run records; evaluate the fine-tuned model and produce curves/metrics | Experimental setup, reproduction instructions, run configurations, initial quantitative results, and documentation |
| All | Document initial attempts and lessons; assemble, review, and submit the report | Problem and motivation, related work, interpretation, limitations, next steps, actual contributions, and repository link |

Tasks may run in parallel: model checks, data/correspondence checks, and report drafting can begin independently. Distillation requires verified teacher targets and a working student; fine-tuning requires the resulting student checkpoint. Quantitative segmentation results require fine-tuning and the evaluator to work.

### Practical scope for the remaining work

Status (October 23, 2026): the dataset, registered Area 3 views, camera metadata, GPU, and runnable code were confirmed, and the end-to-end pilot below has been run. Its records are in `docs/results/2026-10-22-distill-pilot/`.

Keep the experimental target to one small end-to-end pilot, using available components and existing run artifacts wherever possible:

1. **Inspect readiness and existing evidence.** Identify what already runs, the exact data available, and which artifacts can be reused. Check the student forward/backward pass and evaluator. Verify one real image-to-point alignment and that teacher targets contain valid matches.
2. **Run a short sanity attempt.** Use a small fixed sample to check feature dimensions, the validity mask, finite loss, student gradients, and checkpoint loading. Record corrections and failures; synthetic or debugging outputs must be labeled as such.
3. **Run the baseline pilot.** Use a documented subset of training rooms and available registered views. Distill into DGCNN, then fine-tune the pretrained student with semantic labels and evaluate on separate validation rooms. Set the run length using measured step/evaluation time and available compute. Save the actual number of updates and completed stages.
4. **Assemble the evidence and report.** Use the existing logs to produce distillation/fine-tuning curves, initial validation metrics, and one prediction-versus-ground-truth figure. Write methods and related work while runs execute. Explain which conclusions the small pilot can and cannot support.

The sanity attempt and pilot document initial iteration; explain their different purposes and what changed. They are not a controlled comparison of improved methods. Reuse earlier attempts if available, retaining their original run IDs. No additional ablation, image-selection method, teacher variant, or full 25%/100% experiment matrix is assigned before the midterm.

If teacher correspondence, data access, or training blocks the pilot, name the blocker, owner, completed stages, and missing artifacts in the report. Seek course guidance if the mandatory baseline evidence cannot be produced. A report draft or scratch-only training run must not be presented as completion of DINOv2-to-DGCNN distillation.

### Baseline protocol and saved evidence

| Item | Required record |
|---|---|
| Data and splits | Exact training/validation room lists, view IDs, class mapping, normalization, block/point sampling, ignored labels, and stable point IDs |
| Separation | Validation rooms reserved from Areas 1–4 and 6; Area 5 held out for final testing; neither validation nor test rooms used for distillation or fine-tuning |
| Teacher and correspondence | DINOv2-S configuration, frozen weights, feature shapes, geometry/visibility checks, aggregation rule, valid-point fraction, and cached-target location |
| Student and losses | Actual DGCNN/head settings; masked cosine loss for distillation; cross-entropy for semantic fine-tuning |
| Run provenance | Contributor, code commit, seed, dependency environment, hardware, actual commands, resolved configuration, and completed updates |
| Distillation | Loss log/curve and pretrained student checkpoint; explicitly document zero-match batches and failed attempts |
| Fine-tuning | Training/validation logs, loss curve, checkpoint selected by validation mIoU, and selected epoch/update |
| Evaluation | mIoU, per-class IoU, overall accuracy, confusion matrix, evaluation coverage, and absent-class policy |
| Figures | An identified correspondence example and validation prediction/ground-truth example, with links to source runs and data samples |

Count each evaluated original point once. If blocks overlap, merge predictions by point ID before calculating the confusion matrix. If the pilot evaluates only a fixed point sample, document the sampling and coverage and label the metrics accordingly. Do not present sample-level or incomplete-class metrics as full-dataset benchmark scores.

Measured pilot results (seed 0, 25% labelled rooms, all points of the 42 validation rooms): best validation mIoU 44.19% with the Area 3 distilled initialisation and 39.64% for the matched scratch control. Per-stage records are listed in the [midterm overview](midterm_overview.md#baseline-evidence-and-results).

### Report structure and checklist

Suggested structure within 4–5 pages:

1. **Problem, motivation, and objective:** Explain indoor point labeling for non-experts and the motivation for transferring pretrained image features. State the midterm objective as reproducing the shared distilled baseline.
2. **Related work:** Connect DGCNN to the student and mIoU, DINOv2 to the teacher, DINO in the Room to the transfer pipeline, and Stanford 2D-3D-S/S3DIS to the data.
3. **Data and method:** Describe actual splits/preparation, model inputs/outputs, teacher targets, distillation and fine-tuning losses, and evaluation. Use an architecture diagram or table if space permits.
4. **Implementation and initial evidence:** Explain initial attempts/configurations, corrections, completed stages, our curves/metrics, and representative outputs. Distinguish a pilot from a full reproduction and label unfinished stages.
5. **Discussion and next steps:** Describe actual risks and blockers, two or three concrete next steps, member contributions, and the repository link. Individual research questions are deferred until after the midterm.

- [ ] The problem, motivation, and at least one objective are clear.
- [ ] The DINOv2-to-DGCNN baseline is implemented and explained using actual model details.
- [ ] Data sources, preparation, room splits, losses, and evaluation are documented.
- [ ] At least one cited paper explicitly supports the baseline or metric; at least 2–3 relevant works are cited overall.
- [ ] Initial attempts/configurations and changes or lessons are recorded.
- [ ] Own baseline outputs, logs, or plots establish reproduction progress; initial numerical results are included where available.
- [ ] Completed distillation, fine-tuning, and evaluation stages have identifiable artifacts; missing stages are explicitly reported.
- [ ] Challenges, risks, and two or three specific next steps are stated.
- [ ] Actual contributions, citations, and the GitHub link are included.
- [ ] The report and repository documents agree on scope and evidence.

Suggested next steps: finish any incomplete baseline stage; consolidate a reproducible baseline and analyze its limitations; define each member's research question and evaluation plan after the midterm.

## After the midterm: individual research questions

The shared baseline is the starting point for subsequent studies. Each member owns an individual research question, to be defined after reviewing the midterm evidence. No specific question or improvement is assigned in advance.

| Owner | Post-midterm responsibility |
|---|---|
| Meltem | Define and document an individual RQ; implement its study; contribute results and analysis to the shared report and presentation |
| Nick | Define and document an individual RQ; implement its study; contribute results and analysis to the shared report and presentation |
| Minki | Define and document an individual RQ; implement its study; contribute results and analysis to the shared report and presentation |
| Sriram | Define and document an individual RQ; implement its study; contribute results and analysis to the shared report and presentation |
| All | Agree on feasible scope and shared evaluation conventions; maintain a reproducible baseline; integrate findings and account for compute use |

For each RQ, record the question, hypothesis, baseline comparison, controlled variables, data/splits, primary metric, compute scope, owner, and evidence needed to answer it. Earlier ideas such as scratch-versus-distilled comparisons or label-budget studies may be considered then; they are not an already committed experiment matrix.

## Video presentation

**Course deadline: December 4, 2026, 6:00 PM ET. Maximum length: five minutes.**

| Owner | Deliverable |
|---|---|
| Meltem | Model and prediction visuals; explanation of own RQ findings |
| Nick | Dataset/correspondence visuals, video assembly, and explanation of own RQ findings |
| Minki | Teacher/distillation explanation and own RQ findings |
| Sriram | Baseline/evaluation summary, quantitative figures, and own RQ findings |
| All | Select the main findings, write/review the script, rehearse, verify claims, and submit through the course Google Form |

Present the problem, shared baseline, individual investigations, strongest evidence, and limitations within the five-minute limit.

## Peer review

**Course activity: December 5–6, 2026. Responses due December 6, 11:59 PM ET.**

Each member completes their assigned peer reviews and answers questions about their work. Meltem covers model details, Nick data/correspondence, Minki teacher/distillation, and Sriram evaluation and experiment records. All members are responsible for ensuring every project question receives a response.

## Final report

**Course deadline: December 9, 2026, 11:59 PM ET.**

| Owner | Writing and evidence responsibilities |
|---|---|
| Meltem | Shared model/visualization methods; own RQ methods, results, and limitations |
| Nick | Shared dataset/correspondence methods; own RQ methods, results, and limitations; coordinate the report document |
| Minki | Shared teacher/distillation methods; own RQ methods, results, and limitations |
| Sriram | Shared training/evaluation protocol and baseline results; own RQ methods, results, and limitations; reproduction records |
| All | Introduction, related work, synthesis, discussion, conclusions, actual contribution breakdown, and final review/submission |

Include the reproducible shared baseline, evidence answering the agreed RQs, meaningful comparisons and failure analysis, and clear limits on conclusions. Submit through Canvas. Optional teammate contribution forms are also due.

[Project repository](https://github.com/meltemsahinozkoc/pix2point)
