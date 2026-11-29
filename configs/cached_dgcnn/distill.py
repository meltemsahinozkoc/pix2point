import os as __os
from ditr_dgcnn.splits import load_split as __load_split

_base_ = ["dataset.py"]
__split = __load_split(__os.environ["S3DIS_SPLIT"], require_class_names=True)
save_path = __os.environ["DISTILL_RUN"]
# Historical reference horizon, chosen from measured runtime (not convergence).
epoch = 47
eval_epoch = 47
evaluate = False
model = dict(type="CachedDGCNNDistiller", in_channels=6, k=20, emb_dims=1024,
             teacher_dim=384, criteria=[dict(type="CosineLoss", loss_weight=1.0)])
data = dict(train=dict(phase="distill", rooms=sorted(__split["distill_train"]),
                       teacher_index=__os.environ["ALIGNED_INDEX"]))
# Follow-up objectives (relation / region). Unset PA_FOLLOWUP keeps the baseline config.
if __os.environ.get("PA_FOLLOWUP"):
    model = dict(type="FollowupDGCNNDistiller", in_channels=6, k=20, emb_dims=1024, teacher_dim=384,
                 criteria=[dict(type="CosineLoss", loss_weight=1.0)],
                 point_weight=float(__os.environ.get("PA_POINT_WEIGHT", "1")),
                 relation_weight=float(__os.environ.get("PA_RELATION_WEIGHT", "0")),
                 region_weight=float(__os.environ.get("PA_REGION_WEIGHT", "0")),
                 region_temperature=float(__os.environ.get("PA_REGION_TAU", "0.07")))
    data = dict(train=dict(type="FollowupS3DISBlocks", phase="distill", rooms=sorted(__split["distill_train"]),
                           teacher_index=__os.environ["ALIGNED_INDEX"],
                           region_root=__os.environ.get("PA_REGION_ROOT") or None))
hooks = [dict(type="CheckpointLoader", strict=True),
         dict(type="IterationTimer", warmup_iter=2), dict(type="InformationWriter"),
         dict(type="CheckpointSaver"), dict(type="CachedEncoderSaver", filename="encoder_last.pth")]
