# Pixels to Points (pix2point)

### Distilling 2D Foundation Representations into a Lightweight 3D Scene Model

11-785 Introduction to Deep Learning, Carnegie Mellon University, Fall 2026

## Project direction

Can pretrained 2D visual representations help a 3D model label indoor point clouds? We study semantic segmentation: assigning each point a class such as wall, floor, chair, or table.

**The midterm deliverable is the shared DINOv2-to-DGCNN distillation baseline, including supervised fine-tuning and initial evaluation.** A DGCNN trained only from scratch is a possible later comparison; it does not replace the agreed midterm baseline. Improvements are not required for the midterm. Individual research questions will be defined after the midterm, using the shared baseline and its observed limitations.

The current work is baseline implementation and reproduction inspired by [DINO in the Room](https://arxiv.org/abs/2503.18944). The midterm should explain what we implemented and show evidence from our own runs. It should not claim a new method or an improvement that has not been tested.

See [workplan.md](docs/workplan.md) for tasks, owners, course deadlines, and submission requirements.

## Midterm baseline

| Stage | Input and operation | Output or training objective |
|---|---|---|
| Teacher features | A frozen DINOv2-S processes registered RGB images | 384-dimensional patch features; no teacher weight updates |
| Image-to-point correspondence | Camera geometry and visibility associate image features with 3D points; average valid observations and cache targets | One teacher target and validity mask per matched point |
| Student distillation | DGCNN processes XYZ + RGB point blocks; a projection head maps student features into the teacher feature space | Minimize cosine-alignment loss on points with valid teacher targets |
| Supervised fine-tuning | Replace the projection head with a 13-class segmentation head and train the pretrained student on labeled points | Minimize cross-entropy; produce 13 class scores per point |
| Evaluation | Evaluate the fine-tuned student on separate validation rooms | mIoU, per-class IoU, overall point accuracy, and a prediction example |

DGCNN uses EdgeConv to learn relationships between neighboring points, with neighborhoods updated in feature space. DINOv2 supplies visual feature targets during pretraining. At inference, the student uses XYZ + RGB point clouds without the image teacher or separate camera views.

For a valid matched point, the distillation loss is one minus the cosine similarity between the projected student feature and the teacher target. Average this loss over valid matches only. Skip batches with no valid matches and record their frequency. Fine-tuning uses cross-entropy over valid semantic labels. Report these as separate training stages and losses.

Record the implemented layer widths, input channels, neighborhood size, points per block, projection dimension, optimizer, learning rate, batch size, seed, and training duration. Use the actual implementation in the report's model diagram or table.

## Midterm tasks and owners

| Task | Owner | Required output |
|---|---|---|
| Update README and workplan on main | Sriram | Consistent baseline scope, tasks, owners, and course deadlines |
| Prepare data and image-to-point mapping | Nick | Exact room/view lists, preprocessing, stable point IDs, visibility masks, and one checked alignment example |
| Implement and check the student | Meltem | DGCNN, projection and segmentation heads, documented tensor shapes, and a working forward/backward pass |
| Prepare teacher targets and distillation | Minki, with Nick | Frozen teacher extraction, valid cached targets, cosine loss, and distillation outputs |
| Run distillation, fine-tuning, and evaluation | Sriram, with Minki and Meltem | Saved configurations, logs, checkpoints, validation metrics, and learning curves |
| Prepare a prediction figure | Meltem, with Sriram | Ground truth and prediction for an identified validation sample |
| Assemble and review the report | All | A 4–5-page report with related work, own baseline evidence, challenges, next steps, actual contributions, and repository link |

These are assignments, not claims of completion. The submitted contribution breakdown must reflect work actually performed.

## Scope and feasibility

Data access, GPU compute, and a runnable end-to-end implementation were confirmed for the midterm pilot (see Baseline evidence and results).

The smallest useful experimental target is a **small end-to-end baseline pilot** using a documented training subset and separate validation rooms. Reuse existing code, cached features, and completed runs when available. Use a fixed set of available registered training views and record their correspondence coverage. Keep one configuration and one labeled training subset for this pilot.

First check that real data loads, teacher targets are correctly aligned, the student trains, and evaluation works. Then run a short distillation attempt followed by supervised fine-tuning and evaluation. Measure step and evaluation times before setting the run length; do not assume a particular epoch count will finish within the available time.

Document initial iterations through an alignment/training sanity attempt and the end-to-end pilot, including changes, failures, and lessons. A sanity check alone does not demonstrate the complete baseline. New methods, optimized image selection, broad hyperparameter searches, and the full 25%/100% comparison are outside the midterm task list. Individual research questions come after the midterm.

If correspondence or training remains blocked, report the actual implementation status and missing evidence. An incomplete pipeline must be labeled incomplete; documentation or a scratch-only run does not establish completion of the agreed distilled baseline.

## Dataset and evaluation

**[Stanford 2D-3D-S / S3DIS](https://sdss.redivis.com/datasets/f304-a3vhsvcaf)** provides indoor point clouds with 13 semantic classes, with registered imagery and geometry supporting image-to-point feature transfer.

- Training pool: Areas 1–4 and 6, after reserving validation rooms.
- Validation: fixed, documented rooms from that pool, excluded from all training and distillation.
- Final test: Area 5, excluded from training, distillation, and model selection.
- Midterm pilot: record the actual training/validation rooms, registered views, point counts, and labeled subset. Do not describe a small-subset pilot as a full benchmark reproduction.

Split by room before sampling point blocks. Document normalization, class mapping, ignored labels, point sampling, and stable point IDs. Use validation mIoU to select the fine-tuned checkpoint.

For class c, IoU = TP / (TP + FP + FN). mIoU averages the class IoUs and gives each evaluated class equal weight. DGCNN's semantic segmentation work supports this choice of baseline architecture and evaluation metric.

Compute metrics from a confusion matrix over the declared evaluation points. For overlapping blocks, combine predictions by original point ID before counting points. If only a fixed validation-point sample can be evaluated for the pilot, disclose its sampling rule and coverage, count each evaluated point once, and label the result as sample-level pilot evaluation. Report absent-class and ignored-label handling; a score over fewer represented classes is not directly comparable to a full 13-class benchmark score.

## Baseline evidence and results

For each reported attempt, save the code commit, contributor, seed, environment, actual commands, configuration, room/view lists, logs, and checkpoints. Preserve separate distillation and fine-tuning curves, validation metric output, teacher-match coverage, and the source of every figure. Record actual training duration and hardware; include memory measurements if already available.

A separate [cached DITR / DGCNN framework](docs/cached_dgcnn_baseline.md) reuses the original DINO in the Room trainer with the precomputed dense DINOv2-S cache and Meltem's preserved student. It includes portable setup, distillation, strict encoder transfer, fine-tuning, a matched scratch command, and full-room evaluation.

The midterm pilot (Minki, October 22, 2026) is recorded in [`docs/results/2026-10-22-distill-pilot/`](docs/results/2026-10-22-distill-pilot/). Commands, design decisions and limitations are in the [distillation runbook](docs/distillation_runbook.md); the student model is described in [`docs/dgcnn_student.md`](docs/dgcnn_student.md).

| Evidence | Status |
|---|---|
| Verified image-to-point correspondence and teacher targets | Done for Area 3: camera convention `w2c_opencv`, median depth error 1–13 mm; 3,704 frames, 21 rooms, 94.0% of points with a valid target (`registration/`, `targets/`) |
| Distillation run, loss curve, and pretrained student checkpoint | Done: 16 Area 3 training-pool rooms, 3,000 updates, masked cosine loss 0.370 → 0.173 (`distill/`, `report/distill_curves.png`) |
| Fine-tuning run, loss curve, and segmentation checkpoint | Done for the distilled initialisation and a matched scratch control: 25% labelled rooms (41), 3,000 updates each (`finetune-*/`, `report/finetune_curves.png`) |
| Validation metrics and prediction figure | Done on all points of the 42 validation rooms: best mIoU 44.19% distilled vs 39.64% scratch, seed 0; Area 5 not used (`report/metrics.md`, `report/pred_*.png`) |

Checkpoints are on the KT2 server; their SHA256 hashes are in `checkpoints.sha256`. This is one seed and one distillation Area, so the size of the gap is not yet established.

The report should cite DGCNN, DINOv2, DINO in the Room, and the dataset as relevant; explain the model, losses, data, and metrics; show initial iteration evidence; and discuss current challenges and two or three next steps. Improvements are not required at this stage.

## After the midterm

Each member will define an individual research question grounded in the shared baseline and midterm findings. Record the question, hypothesis, controlled comparison, metric, compute scope, and owner before running the associated study. Specific questions and assignments are not yet decided.

The earlier scratch-versus-distilled comparison and 25%/100% label budgets remain possible experiments to consider during that planning. They are not four required midterm runs or a fixed post-midterm experiment list.

## Reproduce the cached DITR / DGCNN framework

This framework uses the **original DINO in the Room trainer** with the precomputed dense DINOv2-S caches and Meltem's preserved DGCNN. Main's existing distillation code remains available. The [detailed runbook](docs/cached_dgcnn_baseline.md) explains environment requirements, settings, resume, outputs and metrics.

### Install the data

Download **`Stanford3dDataset_v1.2.zip`** from the [S3DIS ETH mirror](https://cvg-data.inf.ethz.ch/s3dis/) and **`area_3_no_xyz.tar`** from [Stanford2D3DS / Redivis](https://sdss.redivis.com/datasets/f304-a3vhsvcaf). Redivis may require sign-in and access approval. Use original S3DIS v1.2 coordinates; the separate `Aligned_Version` is rotated and does not match the camera geometry used here. Keep all 23 Area 3 annotation folders and complete RGB, depth and pose folders:

```text
/path/to/your/DB/
├── S3DIS/Stanford3dDataset_v1.2/Area_3/<room>/Annotations/*.txt
└── Stanford2D3DS/area_3/data/
    ├── rgb/*.png
    ├── depth/*.png
    └── pose/*.json
```

XYZ comes from S3DIS, so the 2D dataset's `no_xyz` archive is sufficient. Check the top-level archive folders, then extract into your storage directory without removing path components:

```bash
export DB_ROOT=/path/to/your/DB
export DOWNLOAD_ROOT=/path/to/your/downloads
unzip -l "$DOWNLOAD_ROOT/Stanford3dDataset_v1.2.zip" | head -20
tar -tf "$DOWNLOAD_ROOT/area_3_no_xyz.tar" | head -20
mkdir -p "$DB_ROOT/S3DIS" "$DB_ROOT/Stanford2D3DS"
unzip "$DOWNLOAD_ROOT/Stanford3dDataset_v1.2.zip" -d "$DB_ROOT/S3DIS"
tar -xf "$DOWNLOAD_ROOT/area_3_no_xyz.tar" -C "$DB_ROOT/Stanford2D3DS"
```

The target folders are `S3DIS/Stanford3dDataset_v1.2/Area_3` and `Stanford2D3DS/area_3/data`. If an archive adds an outer wrapper directory, move its extracted dataset folder to match the layout above. The scripts use this layout and do not download datasets.

### Generate the teacher cache

From this training checkout, create a separate pinned preprocessing checkout and environment:

```bash
export PIX2POINT_ROOT="$PWD"
export DB_ROOT=/path/to/your/DB
export PREP_ROOT="$(dirname "$PIX2POINT_ROOT")/pix2point-aligned"
git clone --branch aligned-data-generation --single-branch \
  https://github.com/meltemsahinozkoc/pix2point.git "$PREP_ROOT"
git -C "$PREP_ROOT" checkout --detach c95092d66d54cf835fadbac62f23388a174a0542
python3.11 -m venv "$PREP_ROOT/.venv"
export PREP_PYTHON="$PREP_ROOT/.venv/bin/python"
"$PREP_PYTHON" -m pip install 'numpy<2'
"$PREP_PYTHON" -m pip install torch==2.4.1 torchvision==0.19.1 \
  --index-url https://download.pytorch.org/whl/cu124
PYTHON="$PREP_PYTHON" bash "$PREP_ROOT/scripts/setup_aligned_data.sh" "$DB_ROOT"
PYTHON="$PREP_PYTHON" bash "$PREP_ROOT/scripts/generate_area3.sh" "$DB_ROOT" --device cuda:0
```

The [PyTorch wheel command](https://pytorch.org/get-started/previous-versions/#v241) targets the checked CUDA 12.4 stack. Setup downloads pinned official DINOv2-S (`dinov2_vits14`, code `7764ea0f`), freezes it and checks a CPU forward pass. Weights and their setup record go under `$DB_ROOT/torch_hub/`.

Generation saves stable point rows, projects raw XYZ into cameras, checks depth visibility, extracts 384×37×37 image feature maps, bilinearly samples visible point features, averages views, L2-normalizes and verifies each cache. It processes the complete 23-room / 3,704-image input. It creates 21 teacher caches; `hallway_5` and `storage_2` have source arrays but no cache because the current selector uses matching camera-room names. Neighboring-room images are not used. Both rooms are held out in the supplied training split. Repeating generation reuses compatible completed rooms; conflicting or partial outputs fail for inspection.

```bash
export S3DIS_CACHE_ROOT="$DB_ROOT/pix2point/room_arrays"
export ALIGNED_INDEX="$DB_ROOT/pix2point/teacher/Area_3/index.json"
```

These paths connect the generated arrays and verified cache index to training. Keep the teacher arrays, metadata and `verification.json` together. For existing copied caches, rebase the index's `root` paths and preserve verified metadata bytes; see the runbook.

### Train and evaluate

Prepare the pinned official DITR environment with CUDA 12.4 available and `uv` installed:

```bash
export DITR_ROOT=/path/to/ditr
git clone https://github.com/RWTHVision/ditr.git "$DITR_ROOT"
git -C "$DITR_ROOT" checkout --detach f66d1dadb82e97ded7750567a043e4783305b01c
uv sync --locked --project "$DITR_ROOT" --python 3.11
export PYTHON="$DITR_ROOT/.venv/bin/python"
bash "$PIX2POINT_ROOT/scripts/setup_cached_dgcnn.sh" \
  --ditr-root "$DITR_ROOT" --python "$PYTHON" --install

export S3DIS_SPLIT="$PIX2POINT_ROOT/configs/cached_dgcnn/area3_18train_5val.json"
export RUN_ROOT="$DB_ROOT/pix2point-runs/cached-dgcnn-seed0"
export DISTILL_RUN="$RUN_ROOT/distill"
export FINETUNE_RUN="$RUN_ROOT/finetune"
export SCRATCH_RUN="$RUN_ROOT/scratch"
export CUDA_VISIBLE_DEVICES=0
"$PYTHON" -m ditr_dgcnn train --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/distill.py"
export DISTILLED_ENCODER="$DISTILL_RUN/model/encoder_last.pth"
"$PYTHON" -m ditr_dgcnn train --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/finetune.py"
"$PYTHON" -m ditr_dgcnn train --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/scratch.py"
export SEGMENTATION_CHECKPOINT="$FINETUNE_RUN/model/model_best.pth"
export EVAL_RUN="$RUN_ROOT/evaluate-finetune"
"$PYTHON" -m ditr_dgcnn test --config-file "$PIX2POINT_ROOT/configs/cached_dgcnn/evaluate.py"
```

The pipeline is **cache → masked cosine distillation → strict encoder transfer → supervised cross-entropy fine-tuning → full-room evaluation**. Scratch uses the same supervised settings with a fresh encoder/classifier. To evaluate scratch, set `SEGMENTATION_CHECKPOINT="$SCRATCH_RUN/model/model_best.pth"` and a new `EVAL_RUN`, then repeat the test command. All stages use the same 18 training rooms and five held-out validation rooms; no Area 5 data is used. Student training never runs DINOv2. Scratch performance for this adapter has not yet been measured.

| Code | Responsibility |
|---|---|
| Preprocessing checkout: `aligned_data/{rooms,geometry,teacher,pipeline,batch}.py` | Point IDs, projection/visibility, frozen teacher, target aggregation, verified area generation |
| `src/ditr_dgcnn/{cache,data}.py` | Dense target lookup by original point ID, sampled blocks and complete room fragments |
| `src/ditr_dgcnn/{model,trainer,checkpoint,runtime}.py` | DGCNN integration, empty-target skip, strict transfer, original DITR lifecycle |
| `src/ditr_dgcnn/_vendor/` | Unchanged Meltem model/sampler source and provenance |
| `configs/cached_dgcnn/` and `ditr_dgcnn.metrics` | Shared split/settings, stage entry configs and independently checked full-room metrics |

Datasets, caches, weights, checkpoints and training/evaluation outputs stay on your storage disk, outside Git. The runbook includes resume and test commands, the historical adapter result, and the distinction between block validation and full-room metrics.

## Team

| Member | Primary responsibility |
|---|---|
| Meltem Sahin Ozkoc (msahinoz) | DGCNN implementation, model interfaces, and visual diagnostics |
| Wooseok (Nick) Kim (wooseokk) | Dataset, preprocessing, geometry, and correspondence |
| Minki Kim (minkik) | DINOv2 teacher, feature targets, and distillation |
| Sriram Srini (srirams2) | Training integration, evaluation, experiment records, and documentation |

## Course deadlines

Dates are retained from the supplied team workplan. Only course deadlines are listed; there are no internal checkpoints.

| Course deliverable | Deadline (Eastern Time) |
|---|---|
| Project proposal | September 28, 2026, 11:59 PM |
| Midterm report, 4–5 pages | October 23, 2026, 11:59 PM |
| Five-minute video presentation | December 4, 2026, 6:00 PM |
| Peer-review weekend | December 5–6, 2026; responses due December 6, 11:59 PM |
| Final report | December 9, 2026, 11:59 PM |

## References

1. Wang et al. (2019). [Dynamic Graph CNN for Learning on Point Clouds](https://arxiv.org/abs/1801.07829).
2. Oquab et al. (2024). [DINOv2: Learning Robust Visual Features without Supervision](https://arxiv.org/abs/2304.07193).
3. Knaebel et al. (2026). [DINO in the Room](https://arxiv.org/abs/2503.18944).
4. Armeni et al. (2017). [Joint 2D-3D-Semantic Data for Indoor Scene Understanding](https://arxiv.org/abs/1702.01105).
