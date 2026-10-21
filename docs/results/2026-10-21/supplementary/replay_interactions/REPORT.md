# Exploratory frozen-index replay interactions

Exploratory design chosen after inspecting initial seed0 ordinary-noisy versus full clean-graph replay sample accuracy; not prespecified primary analysis.

EXPLORATORY_FIXED_VALIDATION_BLOCK_FROZEN_INDEX_FACTORIAL: not full-validation results, an adaptive graph method, or causal proof

First letter selects G2 source; second selects G3 source. N=noisy original path, C=clean original path. All four cells receive the SAME corrupted RGB and unchanged G1.
All G2/G3 source indices are computed once on their ORIGINAL clean/noisy paths. Mixed CN/NC cells NEVER recompute G3 after changing G2/intermediate features.
Mixed graph/feature compatibility and nonlinear network/metric responses are inseparable in these descriptive contrasts; no downstream-adaptation or general causal claim is supported.
Per-block confusion metrics and pooled confusion metrics are separate. Pooled mIoU is computed from summed confusions, never by averaging block mIoU. Models/budgets/seeds are never pooled together.

| Policy | Labels | Seed | Cell | Points | Pooled accuracy % | Pooled mIoU % | IoU classes |
|---|---|---|---|---:|---:|---:|---:|
| dynamic | 25% | 0 | NN | 20480 | 51.601562 | 24.516552 | 12 |
| dynamic | 25% | 0 | CN | 20480 | 43.686523 | 21.615555 | 12 |
| dynamic | 25% | 0 | NC | 20480 | 46.459961 | 21.033664 | 13 |
| dynamic | 25% | 0 | CC | 20480 | 42.309570 | 19.127308 | 13 |
| geometry_limited | 25% | 0 | NN | 20480 | 43.852539 | 20.254131 | 13 |
| geometry_limited | 25% | 0 | CN | 20480 | 37.348633 | 17.514518 | 13 |
| geometry_limited | 25% | 0 | NC | 20480 | 43.037109 | 20.294216 | 13 |
| geometry_limited | 25% | 0 | CC | 20480 | 36.420898 | 17.457094 | 13 |
| static_xyz | 25% | 0 | NN | 20480 | 58.847656 | 27.401026 | 12 |
| static_xyz | 25% | 0 | CN | 20480 | 58.847656 | 27.401026 | 12 |
| static_xyz | 25% | 0 | NC | 20480 | 58.847656 | 27.401026 | 12 |
| static_xyz | 25% | 0 | CC | 20480 | 58.847656 | 27.401026 | 12 |
| dynamic | 100% | 0 | NN | 20480 | 40.361328 | 23.367162 | 12 |
| dynamic | 100% | 0 | CN | 20480 | 25.561523 | 14.433389 | 12 |
| dynamic | 100% | 0 | NC | 20480 | 35.170898 | 20.761060 | 12 |
| dynamic | 100% | 0 | CC | 20480 | 18.364258 | 9.790363 | 12 |
| dynamic | 25% | 1 | NN | 20480 | 58.071289 | 26.953803 | 12 |
| dynamic | 25% | 1 | CN | 20480 | 41.376953 | 20.393876 | 12 |
| dynamic | 25% | 1 | NC | 20480 | 49.560547 | 24.932712 | 12 |
| dynamic | 25% | 1 | CC | 20480 | 38.964844 | 19.523310 | 12 |
| dynamic | 25% | 2 | NN | 20480 | 54.340820 | 26.369925 | 12 |
| dynamic | 25% | 2 | CN | 20480 | 42.622070 | 20.891277 | 12 |
| dynamic | 25% | 2 | NC | 20480 | 50.932617 | 24.707677 | 12 |
| dynamic | 25% | 2 | CC | 20480 | 35.961914 | 17.561851 | 12 |
| geometry_limited | 25% | 1 | NN | 20480 | 53.803711 | 28.016936 | 12 |
| geometry_limited | 25% | 1 | CN | 20480 | 40.083008 | 20.485546 | 12 |
| geometry_limited | 25% | 1 | NC | 20480 | 47.534180 | 22.061529 | 12 |
| geometry_limited | 25% | 1 | CC | 20480 | 38.808594 | 18.171130 | 12 |
| geometry_limited | 25% | 2 | NN | 20480 | 47.890625 | 23.164196 | 12 |
| geometry_limited | 25% | 2 | CN | 20480 | 42.060547 | 18.968225 | 12 |
| geometry_limited | 25% | 2 | NC | 20480 | 42.656250 | 20.659762 | 12 |
| geometry_limited | 25% | 2 | CC | 20480 | 38.017578 | 17.774220 | 12 |
| static_xyz | 25% | 1 | NN | 20480 | 36.162109 | 17.046572 | 12 |
| static_xyz | 25% | 1 | CN | 20480 | 36.162109 | 17.046572 | 12 |
| static_xyz | 25% | 1 | NC | 20480 | 36.162109 | 17.046572 | 12 |
| static_xyz | 25% | 1 | CC | 20480 | 36.162109 | 17.046572 | 12 |
| static_xyz | 25% | 2 | NN | 20480 | 43.354492 | 18.835387 | 12 |
| static_xyz | 25% | 2 | CN | 20480 | 43.354492 | 18.835387 | 12 |
| static_xyz | 25% | 2 | NC | 20480 | 43.354492 | 18.835387 | 12 |
| static_xyz | 25% | 2 | CC | 20480 | 43.354492 | 18.835387 | 12 |

Interaction = CC − CN − NC + NN, in pp. Per-block contrasts are stored separately; no uncertainty/significance claim is made.

| Policy | Labels | Seed | Metric | CN − NN pp | NC − NN pp | CC − NN pp | Interaction pp |
|---|---|---|---|---:|---:|---:|---:|
| dynamic | 25% | 0 | mIoU | -2.900997 | -3.482888 | -5.389244 | 0.994641 |
| dynamic | 25% | 0 | point_accuracy | -7.915039 | -5.141602 | -9.291992 | 3.764648 |
| geometry_limited | 25% | 0 | mIoU | -2.739614 | 0.040084 | -2.797037 | -0.097508 |
| geometry_limited | 25% | 0 | point_accuracy | -6.503906 | -0.815430 | -7.431641 | -0.112305 |
| static_xyz | 25% | 0 | mIoU | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static_xyz | 25% | 0 | point_accuracy | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| dynamic | 100% | 0 | mIoU | -8.933773 | -2.606102 | -13.576799 | -2.036923 |
| dynamic | 100% | 0 | point_accuracy | -14.799805 | -5.190430 | -21.997070 | -2.006836 |
| dynamic | 25% | 1 | mIoU | -6.559926 | -2.021091 | -7.430493 | 1.150525 |
| dynamic | 25% | 1 | point_accuracy | -16.694336 | -8.510742 | -19.106445 | 6.098633 |
| dynamic | 25% | 2 | mIoU | -5.478649 | -1.662248 | -8.808074 | -1.667177 |
| dynamic | 25% | 2 | point_accuracy | -11.718750 | -3.408203 | -18.378906 | -3.251953 |
| geometry_limited | 25% | 1 | mIoU | -7.531390 | -5.955406 | -9.845805 | 3.640991 |
| geometry_limited | 25% | 1 | point_accuracy | -13.720703 | -6.269531 | -14.995117 | 4.995117 |
| geometry_limited | 25% | 2 | mIoU | -4.195971 | -2.504434 | -5.389976 | 1.310430 |
| geometry_limited | 25% | 2 | point_accuracy | -5.830078 | -5.234375 | -9.873047 | 1.191406 |
| static_xyz | 25% | 1 | mIoU | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static_xyz | 25% | 1 | point_accuracy | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static_xyz | 25% | 2 | mIoU | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
| static_xyz | 25% | 2 | point_accuracy | 0.000000 | 0.000000 | 0.000000 | 0.000000 |
