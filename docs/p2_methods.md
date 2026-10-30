# P2 target policies

The method comparison, the Area 3 numbers, and the validation curves are in [patch_alignment.md](patch_alignment.md).

The baseline remains the default: same-room views, direct patch assignment, uniform mean, no reliability weight. Existing teacher JSON files keep that behavior. P2 is selected with optional config fields.

| Field | Values | Role |
|---|---|---|
| patch_assignment | direct, bilinear | Which DINOv2 cells supply the view feature |
| view_selection | all, random, consistency | Which geometrically valid views are kept |
| reliability | none, patch, joint | How those views are weighted |
| aggregation | mean, weighted | mean with reliability none; weighted otherwise |
| max_views | null or integer | Required for random; optional cap for consistency |
| consistency_min_cosine | (0, 1] | Default 0.5 |

selection_seed is the teacher config split_seed. It is not a separate JSON field.

Bilinear interpolation is between patch centers, so a pixel on a patch center matches direct assignment. Reliability uses distance to the assigned patch center and, for joint, the depth residual. A zero factor drops that contribution. Formulas are in src/distillation/p2.py.

Do not point a new policy at an existing baseline target_root. build_targets refuses a cache whose recorded policy differs.

configs_exp/p2/ is written by scripts/write_p2_ablation_configs.py. That script only writes configs. It does not start training.

