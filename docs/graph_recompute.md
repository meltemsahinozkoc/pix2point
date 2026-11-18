# RGB changes and graph recomputation

This diagnostic asks whether downstream neighbor selection should adapt after an
upstream graph intervention. It runs inference with an existing checkpoint;
training, teacher images and aligned caches are unchanged.

Only the RGB channels of the student point cloud change. XYZ, labels, point IDs
and model weights stay fixed. Gaussian noise and brightness scaling are separate
conditions, applied in [0, 1] RGB space before clipping. All passes use eval mode.

G2 and G3 are the neighbor indices used by the second and third EdgeConv stages.

| Condition | G2 | G3 |
| --- | --- | --- |
| Clean reference | Computed from clean input | Computed from clean input |
| Normal corrupted | Computed from corrupted input | Computed from corrupted input |
| Clean replay | Saved clean G2 | Saved clean G3 |
| Partial replay, fixed downstream | Saved clean G2 | Saved G3 from the original corrupted pass |
| Partial replay, recomputed downstream | Saved clean G2 | Recomputed from the intervened features |

The last two rows receive the same corrupted input and use the same G2. Their
prediction difference measures the effect of recomputing G3 after that
intervention. Clean replay requires the original clean input; it is a diagnostic,
not an inference method for inputs whose clean counterpart is unavailable.

## Graph API

`DGCNNSegWithGraphPolicy.forward_with_graphs(x)` returns logits and the three
graphs. `graphs=` retains the existing full replay interface.
`graph_overrides=` fixes only the requested layers; missing layers use their
normal policy on the current features. The two arguments cannot be combined.

```python
model.eval()
with torch.inference_mode():
    _, clean = model.forward_with_graphs(x_clean)
    _, noisy = model.forward_with_graphs(x_noisy)
    fixed, _ = model.forward_with_graphs(
        x_noisy, graph_overrides={"layer2": clean["layer2"], "layer3": noisy["layer3"]}
    )
    adapted, used = model.forward_with_graphs(
        x_noisy, graph_overrides={"layer2": clean["layer2"]}
    )
```

The trained layers, parameter count and checkpoint keys are unchanged. No
intervention is applied by the standard training pipeline.

## Data and interpretation

The pilot format reproduces the original selected blocks and preprocessing from
an existing scratch run. The DITR format uses the current S3DIS fragment loader
and an explicit selection from the declared evaluation split. Keep these cohorts
separate: their training histories, point counts and block preprocessing differ.

Outputs record the checkpoint and data identities, exact point IDs, per-block
and pooled confusion matrices, point accuracy, mIoU with class support, neighbor
overlap and invariant checks. The primary diagnostic is the point-accuracy
change from fixed to recomputed downstream graphs. These are selected-block
measurements, not whole-room benchmark scores. A higher neighbor overlap alone
does not establish better segmentation.

## Run a diagnostic

Use the prepared training environment from the main setup guide. Run from the
repository checkout; set `PYTHONPATH` to include `src` and your official DITR
checkout for the DITR format. Outputs require a new directory for each run.

```bash
export DB_ROOT=/path/to/your/DB
export DITR_ROOT=/path/to/your/ditr
export PYTHONPATH="$PWD/src:$DITR_ROOT${PYTHONPATH:+:$PYTHONPATH}"

# Existing scratch pilot: use its saved config and exact block selection.
python scripts/diagnose_graph_recompute.py \
  --format pilot \
  --checkpoint /path/to/pilot/best.pt \
  --config /path/to/pilot/config.json \
  --selection /path/to/fixed_block_selection.json \
  --corruption gaussian --sigma 0.1 --noise-seed 0 \
  --device cuda:0 --output "$DB_ROOT/graph_recompute/pilot_gaussian"

# Current cached DITR checkpoint: use the matching training receipts and split.
python scripts/diagnose_graph_recompute.py \
  --format ditr \
  --checkpoint /path/to/finetune/model/model_best.pth \
  --training-config /path/to/finetune/config.py \
  --settings /path/to/finetune/pipeline-settings.json \
  --source-root "$DB_ROOT/source_rooms" \
  --split /path/to/area5_split.json \
  --rooms Area_5/WC_1 Area_5/conferenceRoom_1 Area_5/hallway_1 \
  --blocks-per-room 2 \
  --corruption gaussian --sigma 0.1 --noise-seed 0 \
  --device cuda:0 --output "$DB_ROOT/graph_recompute/ditr_gaussian"
```

For a separate brightness condition, replace `--corruption gaussian --sigma 0.1`
with `--corruption brightness --brightness 0.6` and choose a new output directory.
Use a stable checkpoint copy if training may replace the original while the
experiment is running. Match training and evaluation protocols before comparing
scratch and distilled models as a distillation experiment.
