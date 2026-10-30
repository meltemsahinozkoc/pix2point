# Patch alignment

Patch alignment changes only how a DINOv2 feature becomes the teacher's target for a 3D point. The student, the loss, the labels, and the fine-tuning schedule stay fixed. At inference the student sees XYZRGB only. The teacher is not used.

The comparison below is six Area 3 runs, all seed 0. Scratch is the baseline: the same fine-tune with no teacher and a randomly initialised encoder. The other five runs distill on Area 3, then fine-tune from that encoder.

## What stays the same

Teacher features are DINOv2-S at 518 px: a 37 by 37 grid of 384-dimensional patch features. A view is eligible when it belongs to the same room, the point projects in front of the camera and inside the image, and the camera-frame depth is within 0.1 m of the depth map. Two Area 3 rooms, hallway_5 and storage_2, have no assigned images, so they contribute no targets.

The student is the DGCNN used in the distillation pilot. Fine-tuning uses 25% of the labels, seed 0, 30 epochs, and a full held-out validation every epoch: 42 rooms and 39,241,568 points. Best mIoU is the highest validation mIoU. Point accuracy in that column is the accuracy at the same epoch. Last-10 mIoU is the mean of epochs 21-30.

A patch coordinate is the continuous grid position of the projected pixel. Direct assignment uses the patch that contains that coordinate. The centre of patch i is continuous coordinate i + 0.5.

Patch weight and depth weight are

    r_patch = clip(1 - distance(coord, patch centre) / sqrt(0.5), 0, 1)
    r_view = clip(1 - |z_cam - depth| / 0.1, 0, 1)

A factor of 0 drops that contribution. r_patch is 0 at a cell corner. r_view is 0 at the 0.1 m acceptance boundary.

## Methods

| Method | How a patch is chosen | How views are chosen | How views are combined |
|---|---|---|---|
| Scratch | None | None | None. The encoder starts from random weights. |
| joint | The single patch the point falls in | Every geometrically valid view | Patch-centre weight times depth weight |
| random | The single patch the point falls in | 4 valid views sampled per point | Uniform mean |
| consistency | The single patch the point falls in | Views whose cosine with the mean feature is at least 0.5 | Uniform mean |
| bilinear | A bilinear mix of up to 4 neighbouring patches | Every geometrically valid view | Uniform mean of the per-view interpolated features |
| patch reliability | The single patch the point falls in | Every geometrically valid view | Higher weight closer to the patch centre |

Scratch does not build a teacher target. Its config is `configs_exp/distill-pilot/finetune-scratch-25.json`.

joint keeps every valid view of the directly assigned patch. Each view is weighted by r_patch times r_view, then the weighted features are averaged and normalised. A view near the patch centre and close in depth counts more than a view at the patch boundary or at the edge of the depth tolerance. Config: `configs_exp/p2/teacher-area3-joint-reliability.json`.

random uses the same direct patch, but keeps only 4 of the valid views. The sample is seeded by `split_seed` (0). Points are visited in ascending id, and the chosen view indices are sorted. The 4 features are averaged with equal weight. Config: `configs_exp/p2/teacher-area3-random-4.json`.

consistency also uses the direct patch. It keeps every valid view whose feature has cosine at least 0.5 with the normalised mean of the valid direct features for that point. There is no cap on the number of views. If none pass, the highest-scoring view is kept. The kept features are averaged with equal weight. Config: `configs_exp/p2/teacher-area3-consistency.json`.

bilinear does not commit to one patch. The point is placed between patch centres and the four neighbouring patch features are mixed with the usual bilinear weights. Each view is collapsed to one feature this way, then every valid view is averaged with equal weight. A pixel that lands on a patch centre matches direct assignment. Config: `configs_exp/p2/teacher-area3-bilinear-all.json`.

patch reliability uses the direct patch and every valid view, but the weight is only r_patch. Depth agreement makes a view valid or invalid, and it does not change the weight after that. Config: `configs_exp/p2/teacher-area3-patch-reliability.json`.

`configs_exp/p2/` also contains three policies that are not in the table: `teacher-area3-direct-all.json` (the original uniform-mean target), `teacher-area3-bilinear-joint.json`, and `teacher-area3-consistency-joint.json`. Those three were not part of this six-run comparison. The midterm DINOv2-S distilled result, 44.19 mIoU, is the earlier direct-assignment uniform-mean pilot, not one of the five policies above.

The policy implementation is `src/distillation/p2.py`. The default teacher config is still direct assignment and a uniform mean. `scripts/write_p2_ablation_configs.py` only writes configs. It does not start training.

## Results

Scratch matches the midterm report: best mIoU 39.64, point accuracy 74.18, best epoch 23, last-10 mIoU 36.14.

| Method | Best mIoU | Point acc. | Best epoch | Last-10 mIoU | Epoch-30 mIoU | Epoch-30 acc. |
|---|---:|---:|---:|---:|---:|---:|
| Scratch | 39.64 | 74.18 | 23 | 36.14 | 35.66 | 71.24 |
| patch reliability | <u>44.39</u> | **76.17** | 17 | **40.33** | 37.50 | 70.55 |
| random | **44.60** | 74.01 | 29 | <u>40.17</u> | 38.80 | 71.62 |
| bilinear | 43.77 | 74.66 | 25 | 40.10 | 39.46 | 73.82 |
| joint | 42.14 | 71.89 | 25 | 39.40 | <u>39.57</u> | <u>74.88</u> |
| consistency | 43.57 | <u>75.54</u> | 20 | 40.02 | **40.31** | **75.00** |

Rows are ordered by epoch-30 mIoU, lowest at the top. In each score column, **bold** is the highest value and <u>underline</u> is the second highest. Best epoch is not ranked.

At a fixed budget of 30 epochs, consistency is highest, 40.31 against the scratch epoch-30 mIoU of 35.66. The best checkpoint is a different ranking: random 44.60, then patch reliability 44.39. Last-10 mIoU is highest for patch reliability at 40.33. Consistency's best epoch is 20, so that checkpoint is outside the last-10 window. Patch reliability peaks at epoch 17 and is second lowest by epoch 30, above scratch only.

![Validation mIoU for the six runs](docs/results/2026-10-28-patch-alignment/val_miou.png)

The left panel is epoch 30. The right panel is validation mIoU at every epoch. In the figure, scratch is labelled baseline.

Per-class IoU (%) at each run's best epoch:

| Method | ceil. | floor | wall | beam | col. | wind. | door | table | chair | sofa | bookc. | board | clutter |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Scratch | 89.47 | 89.04 | 63.34 | 17.67 | 0.90 | 30.26 | 56.13 | 43.25 | 37.86 | 0.14 | 23.71 | 22.53 | 41.01 |
| patch reliability | 92.53 | 93.09 | **63.55** | 40.07 | **10.75** | <u>33.24</u> | **58.88** | **49.49** | 38.44 | 0.01 | 22.74 | <u>30.65</u> | <u>43.57</u> |
| random | **93.15** | **94.81** | 60.52 | 42.53 | 5.95 | 29.18 | 53.95 | <u>47.99</u> | **44.00** | **14.96** | <u>26.11</u> | 28.19 | 38.39 |
| bilinear | 89.50 | <u>94.05</u> | <u>63.44</u> | **45.74** | 9.23 | 20.71 | <u>58.03</u> | 46.83 | <u>41.78</u> | 3.69 | 24.87 | 29.85 | 41.24 |
| joint | 87.57 | 93.13 | 62.27 | <u>44.63</u> | <u>10.52</u> | 22.09 | 54.69 | 45.86 | 34.89 | <u>5.57</u> | 22.80 | **31.83** | 32.03 |
| consistency | <u>92.73</u> | 93.04 | 62.85 | 37.35 | 7.38 | **35.06** | 57.58 | 46.46 | 41.48 | 1.05 | **28.94** | 18.61 | **43.94** |

Beam is higher than scratch (17.67) for every distilled policy. Bilinear reaches 45.74. Board is lower than scratch only for consistency (18.61 against 22.53). Sofa reaches 14.96 for random and stays near zero for patch reliability (0.01).

These are single-seed Area 3 runs. They are not a variance estimate, and they do not replace the multi-area check.
