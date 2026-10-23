# RGB corruption and graph rewiring: S3DIS pilot

Completed October 21, 2026. Scratch DGCNN; held-out validation rooms; three matched training seeds.

**The 64-candidate geometry constraint improved clean mIoU but did not reduce corruption-related degradation. Replaying clean graphs made dynamic checkpoints worse at every tested seed and severity.** These results revise the initial hypothesis. They do not establish a new robustness method or a DINOv2 distillation result.

## Main results

Mean ± sample standard deviation across training seeds 0, 1, and 2. mIoU is in percent. Drop is clean minus corrupted mIoU, in percentage points. Corruption seed 0 is shared; variability is across training seeds, not repeated corruption draws or confidence intervals.

| Policy | Clean mIoU (%) | σ=0.05 | σ=0.10 (primary) | σ=0.20 | Drop at 0.10 (pp) |
| --- | --- | --- | --- | --- | --- |
| Dynamic | 40.45 ± 0.26 | 36.10 ± 0.57 | 27.61 ± 0.89 | 14.68 ± 1.82 | 12.84 ± 0.71 |
| Geometry-limited (64 candidates) | 41.58 ± 0.44 | 36.65 ± 0.32 | 27.87 ± 1.01 | 13.85 ± 0.52 | 13.72 ± 1.14 |
| Static XYZ | 41.23 ± 0.27 | 36.68 ± 2.27 | 23.44 ± 4.35 | 11.24 ± 5.99 | 17.78 ± 4.62 |

![Matched-seed robustness](media/figures/matched_seed_robustness.png)

At primary σ=0.10, geometry-limited minus dynamic mIoU is **+0.25 ± 0.89 pp**, compared with a clean gain of **+1.13 ± 0.69 pp**. Its reduction in corruption drop is **−0.88 ± 0.53 pp**, negative in all three paired seeds. The primary noisy-score difference is positive only in seed 0. At σ=0.20, geometry-limited has lower mean absolute mIoU than dynamic. Static XYZ has a larger mean drop and substantial seed variation.

The separate 100% room-budget dynamic control uses seed 0 and the same 3,000 updates: σ=0.00: 41.96, σ=0.05: 35.96, σ=0.10: 25.20, σ=0.20: 12.01. This is a fixed-update control, not a graph-policy × label-budget study or evidence that more labels hurt performance.

## Clean-graph replay

Compare ordinary corrupted inference with the **same corrupted input and weights**, replacing graph indices with those saved from the clean forward pass. The first XYZ graph is unchanged. Replay requires a clean counterpart and an extra forward pass, so it is an oracle diagnostic; it is not a performance upper bound.

| RGB σ | Seed 0 gain (pp) | Seed 1 gain (pp) | Seed 2 gain (pp) | Mean ± SD gain (pp) |
| --- | --- | --- | --- | --- |
| 0.05 | -3.49 | -7.85 | -4.20 | -5.18 ± 2.34 |
| 0.10 | -4.69 | -11.14 | -8.86 | -8.23 ± 3.27 |
| 0.20 | -2.09 | -7.02 | -11.40 | -6.83 ± 4.66 |

![Dynamic clean-graph replay gain](media/figures/dynamic_oracle_replay_gain.png)

Primary replay gain is **−8.23 ± 3.27 pp**. Preserving these clean neighborhoods did not recover performance. This does not prove that rewiring is irrelevant or uniquely beneficial: replay jointly changes later graphs, which interact with corrupted features. It measures this intervention, not the fraction of corruption damage caused by graphs.

Supplementary geometry-limited replay at σ=0.10 also worsens mIoU (−7.24 ± 1.42 pp). Static XYZ seed 0 replay exactly reproduces the normal corrupted confusion matrix, as expected.

## Why this is a research question

The original proposal asks whether DINOv2 distillation improves a lightweight student's segmentation and label efficiency. That is a valid research question. This pilot asks a complementary question: **when appearance changes, does retaining clean neighborhoods help, or must feature values and graph construction adapt together?**

[DGCNN](https://arxiv.org/abs/1801.07829) motivates feature-space neighborhoods partly through semantic relations beyond nearby XYZ points. RGB can affect learned features even though the first graph uses XYZ. That is normal model behavior. Color sensitivity already has prior work, including [CTA-seg](https://openaccess.thecvf.com/content/CVPR2025W/XAI4CV/html/Ciprian-Sanchez_Explaining_3D_Point_Cloud_Semantic_Segmentation_Models_Through_Adversarial_Attacks_CVPRW_2025_paper.html); an RGB performance drop alone would be insufficient novelty.

The useful distinction is between observing changed neighbors and testing graph-index interventions. Here, increased graph stability did not yield a smaller mIoU drop, and restoring clean indices worsened predictions. Feature–graph compatibility is a plausible explanation to test, not a mechanism established by these results. A negative answer to the original constraint hypothesis still narrows the design space.

[DINO in the Room](https://arxiv.org/abs/2503.18944) connects 2D foundation-model features to 3D understanding. The next question linking this pilot to the proposal is: **does DINOv2 distillation change RGB sensitivity and the response to graph interventions?** This requires matched scratch/distilled models under the same graph policy and fine-tuning schedule. No teacher or registered images were used here. Correspondence noise, which changes point-to-teacher assignments, remains a separate experiment.

## Graph diagnostics on fixed blocks

These measurements use the same **20,480 raw points in 20 full blocks from 10 validation rooms**: the first two sorted validation rooms per training Area and the first two full blocks per room. This fixed, nonrandom subset is not a full-validation estimate. Semantic edge purity depends on class composition and boundaries. All fixed-block tables below use RGB σ=0.10, noise_seed=0, and mean ± sample SD across training seeds 0, 1, and 2.

| Policy | G2 neighbor Jaccard | G3 neighbor Jaccard | G3 clean edge purity (%) | G3 noisy edge purity (%) |
| --- | --- | --- | --- | --- |
| Dynamic | 0.338 ± 0.040 | 0.238 ± 0.022 | 89.35 ± 0.26 | 82.82 ± 1.23 |
| Geometry-limited (64 candidates) | 0.405 ± 0.019 | 0.384 ± 0.020 | 90.69 ± 0.20 | 86.99 ± 0.49 |
| Static XYZ | 1.000 ± 0.000 | 1.000 ± 0.000 | 86.15 ± 0.00 | 86.15 ± 0.00 |

![Fixed-block graph diagnostics](media/figures/fixed_validation_block_graph_diagnostics.png)

Geometry-limited preserves more neighbors and semantic edge purity on this subset, but that pattern does not translate into lower full-validation mIoU degradation. Every first-layer graph has clean/noisy Jaccard 1; static XYZ has Jaccard 1 in every layer.

Supplementary locality measurements show that dynamic checkpoints select some neighbors outside the 64 XYZ candidates. The fraction of nonself edges outside those candidates is:

| Layer | Clean outside candidates (%) | σ=0.10 outside candidates (%) |
| --- | --- | --- |
| layer2 | 7.20 ± 1.28 | 22.73 ± 5.30 |
| layer3 | 20.55 ± 1.39 | 40.27 ± 2.99 |

Geometry-limited later graphs have zero edges outside those candidate IDs. Physical distances and tie handling are in the [locality report](supplementary/locality/REPORT.md). This describes the neighborhoods selected by separately trained policies on these blocks. It does not measure how often the candidate restriction excludes the unconstrained feature-kNN choices of a geometry-limited checkpoint, or establish a cause of the performance difference.

## Exploratory replay combinations

**This analysis was designed after seeing the first seed-0 replay results.** It uses the fixed blocks above at RGB σ=0.10 and noise_seed=0. Values are mean ± sample SD across training seeds 0, 1, and 2. With corrupted input fixed, N means indices from the original noisy path and C means indices from the original clean path. The first letter selects G2 and the second selects G3. All indices are frozen: mixed cells do **not** recompute G3 after changing G2.

| Policy | NN accuracy (%) | CN accuracy (%) | NC accuracy (%) | CC accuracy (%) |
| --- | --- | --- | --- | --- |
| Dynamic | 54.67 ± 3.25 | 42.56 ± 1.16 | 48.98 ± 2.29 | 39.08 ± 3.18 |
| Geometry-limited (64 candidates) | 48.52 ± 5.00 | 39.83 ± 2.37 | 44.41 ± 2.71 | 37.75 ± 1.22 |
| Static XYZ | 46.12 ± 11.59 | 46.12 ± 11.59 | 46.12 ± 11.59 | 46.12 ± 11.59 |

Replacing either graph separately lowers dynamic sample accuracy in all three seeds. Thus, the observed harm is not limited to replacing both graphs together on these blocks. This does not establish what happens when downstream graphs adapt. NN and CC exactly reproduce ordinary-noisy and full-replay logits; every static cell is identical. See the [exploratory report](supplementary/replay_interactions/REPORT.md) for each seed and descriptive interactions.

This subset has no ground-truth sofa points. Union-supported sample mIoU consequently uses 12 or 13 classes depending on predictions. The table uses point accuracy; stored mIoU includes its class count. Sample scores must not substitute for full-validation mIoU.

## Protocol and limits

- S3DIS v1.2; Areas 1–4 and 6 supply 162 training-pool rooms and 42 validation rooms. Area 5 remains untouched for final testing.
- The 25% budget is 41 labeled rooms, containing 31.2% of training-pool raw points.
- All policies have 983,181 parameters and six XYZRGB input channels, with matched learned layers, initialization and sampled training sequence within each seed. Candidate count is 64 and k=20, including the inherited self-neighbor convention.
- Clean-only training: 30 configured epochs × 100 Adam updates, batch size 4, 1,024 points, learning rate 0.001, 1.5 m blocks and 0.02 m training voxels. A configured epoch is an update budget, not a full room pass. Checkpoints are selected by clean validation mIoU only.
- All 53 full-validation endpoints count each of 39,241,568 raw points exactly once, across 42 rooms and 13 classes. Padding is excluded from metrics but remains model context. Metrics use aggregate confusion matrices.
- Gaussian RGB noise: primary σ=0.10, secondary 0.05/0.20. RGB is scaled to [0,1] and clipped after noise. XYZ, point identity, chunks and noise draws stay fixed across models.
- One split, one corruption draw, one architecture and a short fixed-update schedule. Validation curves fluctuate; convergence is not established. This differs from published multi-vote Area-5 evaluation and nine-channel reference variants.
- Concurrent training times are operational records, not a fair architecture-speed comparison. Replay adds a clean forward pass.

![Completed training curves](media/figures/training_curves_completed.png)

## Next experiments

1. Keep dynamic as the working baseline. Treat geometry-limited as an ablation; current evidence does not justify adopting it for robustness.
2. Test layer-specific interventions with downstream graph recomputation. Compare ordinary RGB augmentation and realistic correlated appearance changes before proposing a specialized method.
3. Add DINOv2-distilled checkpoints and compare scratch/distilled × dynamic/geometry-limited under matched fine-tuning. Test whether distillation stabilizes useful neighborhoods or increases RGB dependence.
4. Freeze the next protocol before new results, repeat key comparisons, then evaluate untouched Area 5. A workshop claim also needs a closer related-work comparison and evidence beyond this Gaussian-noise pilot.

The current result is a reproducible pilot and revised hypothesis, not established publication novelty.

## Evidence and reproduction

- [53 endpoints](metrics/endpoints.csv), [exact endpoint records](metrics/endpoints.json), [per-class IoU](metrics/per_class_iou.csv).
- [Paired policy differences](metrics/paired_policy_differences.csv), [replay pairs](metrics/dynamic_replay_pairs.csv), [training inventory and checkpoint hashes](metrics/training_inventory.csv).
- [Graph diagnostics](metrics/graph_diagnostics.csv), [fixed raw-point selection](metrics/fixed_block_selection.json), [figure values and provenance](metrics/robustness_figure_data.json), [training curves](metrics/training_figure_data.json).
- [Protocol as run](protocol-as-run.md). Exact JSON logs are under `logs/`; analysis-source snapshots are under `source/`. Datasets and checkpoints are not embedded.

Training source commits: `debfbb52d265ffbf97e04da5e7646b1d8a24a123` (seed 0) and `da5d1e4` (repeat configs). Model/data source bytes are identical. Evaluation used those same bytes after documentation commit `339c97e`. Datasets and caches are under `/home/nas3/user/wooseok/DB`.

The repository runbook contains training/evaluation commands. Rebuild the summary with the existing input list and a fresh output directory:

```python
import json, subprocess, sys
from pathlib import Path
inputs = json.loads(Path('.agent_reports/experiments/nick-real-20261021/evaluation-summary-inputs.json').read_text())
subprocess.run([sys.executable, 'scripts/summarize_robustness.py', '--runs', *inputs,
                '--output', 'runs/rebuilt-summary', '--figures'], check=True)
```

Use the recorded environment. `source/` preserves scripts as executed; original experiment paths are provenance, not portable defaults. `report_manifest.json` binds included files by SHA256.
