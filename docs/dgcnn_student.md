# DGCNN student

The student is a DGCNN with EdgeConv layers in plain PyTorch (`src/models/dgcnn.py`). The distillation pilot
trains it through two wrappers that reuse the same encoder modules and state-dict keys:

- `distillation.model.DistillStudent`: encoder plus a point-wise `Conv1d(256, 384, 1)` projection, trained with
  the masked cosine loss against DINOv2-S targets. Only the encoder is saved (`encoder.pt`).
- `models.graph_variants.DGCNNSegWithGraphPolicy` with `graph_mode="dynamic"`: encoder plus dropout 0.5 and a
  `Conv1d(256, 13, 1)` classifier, trained with cross-entropy. With the dynamic graph its forward pass is the
  same as `models.dgcnn.DGCNNSeg`, and checkpoints load strictly into either class.

![Architecture](figures/dgcnn_architecture.png)

`scripts/plot_architecture.py` draws the figure from a forward pass of these classes with the pilot settings.

| Module | Input | Output | Parameters |
|---|---|---|---|
| Encoder (3 EdgeConv layers, 1024-d global feature, 512 → 256 point MLP) | (B, 6, N) xyz + rgb | (B, 256, N) | 979,840 |
| Projection head (stage 1 only) | (B, 256, N) | (B, 384, N) | 98,688 |
| Segmentation head (stage 2) | (B, 256, N) | logits (B, 13, N) | 3,341 |

Pilot settings (`configs_exp/distill-pilot/`): N = 1024 points per 1.5 m × 1.5 m block after 2 cm voxel
subsampling, k = 20, batch 4, Adam with lr 1e-3, 30 epochs × 100 updates per stage. Inputs are x, y centred on
the block, z above the room floor (metres), and RGB / 255. The first graph is built on xyz. Layers 2 and 3
rebuild the kNN graph in feature space. kNN needs N ≥ k and costs O(N²) memory per block.

Differences from the reference S3DIS DGCNN (Wang et al. 2019; antao97/dgcnn.pytorch): 6 input channels instead
of 9, so the first edge MLP is 12 → 64; the classifier has a bias. The `dgcnn.py` docstring lists the details.

## Checks

- `tests/test_dgcnn.py`: kNN against brute force, edge features, shapes, gradients to every parameter on CPU and
  CUDA, permutation equivariance, parameter count, and a forward pass on real S3DIS blocks.
- `scripts/overfit_one_batch.py`, `docs/stage2_overfit/`: one fixed batch of 4 real blocks from
  `Area_1/office_1`. Cross-entropy falls from 2.69 to 0.003 in 200 steps. This checks that the model can fit;
  it is not a result.

## Point identity

Teacher targets are indexed by raw point row in annotation-file concatenation order (`s3dis.load_room`).
`scripts/audit_point_order.py` compared that order with each whole-room `<room>.txt` for all 272 rooms
(`docs/point_identity/room_order_audit.csv`). In 269 rooms the two files hold the same rows, but the order
matches in only 85. A row of `<room>.txt` is therefore not a valid point index. Three rooms have a corrupt
row: the whole-room files of `Area_1/WC_1` and `Area_6/hallway_2`, and `Area_5/office_19/Annotations/ceiling_1.txt`.
