# Shared by fine-tuning and scratch: only initialization/output path differ.
_base_ = ["dataset.py"]
# Historical reference horizon, chosen from measured runtime (not convergence).
epoch = 70
eval_epoch = 70
save_path = ""  # Set by finetune.py, scratch.py, or evaluate.py.
evaluate = True
model = dict(type="CachedDGCNNSegmentor", in_channels=6, num_classes=13,
             k=20, emb_dims=1024, dropout=0.5,
             criteria=[dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1)])
hooks = [dict(type="CheckpointLoader", strict=True),
         dict(type="IterationTimer", warmup_iter=2), dict(type="InformationWriter"),
         dict(type="SemSegEvaluator"), dict(type="CheckpointSaver")]
