import os as __os

_base_ = ["dataset.py"]
save_path = __os.environ["DISTILL_RUN"]
# Historical reference horizon, chosen from measured runtime (not convergence).
epoch = 47
eval_epoch = 47
evaluate = False
model = dict(type="CachedDGCNNDistiller", in_channels=6, k=20, emb_dims=1024,
             teacher_dim=384, criteria=[dict(type="CosineLoss", loss_weight=1.0)])
data = dict(train=dict(phase="distill", teacher_index=__os.environ["ALIGNED_INDEX"]))
hooks = [dict(type="CheckpointLoader", strict=True),
         dict(type="IterationTimer", warmup_iter=2), dict(type="InformationWriter"),
         dict(type="CheckpointSaver"), dict(type="CachedEncoderSaver", filename="encoder_last.pth")]
