# RGB robustness in DGCNN

DGCNN uses XYZ to find a point’s first neighbors. Later layers choose neighbors
using features that depend on RGB. **When RGB changes, does choosing new
neighbors help segmentation? Does learning from DINOv2 change the answer?**

We compare a DGCNN trained from scratch with one pretrained on cached
DINOv2-S features and then fine-tuned with the same labels. To isolate the
effect of the graph, we give a model the same corrupted point cloud twice.
It can choose neighbors again or reuse the neighbors it chose with clean RGB.

[Run the November experiment](experiments/appearance/README.md) for the room
split, training commands, RGB conditions, and graph replay evaluation.

## What we know so far

- **Clean RGB, 25% labeled rooms.** The distilled model scored higher on
  840 validation blocks in all three training seeds. Its average lead was
  **2.10 mIoU points** without color augmentation and **1.58** with it.
- **Corrupted RGB, one distilled checkpoint.** Across all 42 validation rooms,
  choosing neighbors again improved mIoU by **4.76 points** over clean graph
  replay under Gaussian noise. The differences were **+0.13** for channel
  gain and **−0.04** for spatial shading.

All 12 checkpoints in the 25% study have finished training. Only one has
whole-room predictions for all planned RGB conditions. The matched Scratch
comparisons are still needed to tell whether distillation changes robustness.

[November results by seed, graph replay, and split details](docs/results/2026-11-18/validation.md)

The earlier [fixed-block diagnostic](docs/graph_recompute.md) shows how to
change the second layer's graph and inspect the third layer on selected blocks.

In the [October pilot](docs/results/2026-10-21/REPORT.md), restricting neighbors
to 64 nearby candidates improved clean mIoU but increased the drop under
Gaussian noise. See the [pilot runbook](docs/friday_baseline_runbook.md) and
[official DITR baseline setup](docs/ditr_baseline.md) for the earlier experiments.
