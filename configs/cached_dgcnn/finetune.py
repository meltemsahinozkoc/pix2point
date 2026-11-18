import os as __os

_base_ = ["supervised.py"]
save_path = __os.environ["FINETUNE_RUN"]
hooks = [dict(type="CheckpointLoader", strict=True),
         dict(type="CachedEncoderLoader", path=__os.environ.get("DISTILLED_ENCODER")),
         dict(type="IterationTimer", warmup_iter=2), dict(type="InformationWriter"),
         dict(type="SemSegEvaluator"), dict(type="CheckpointSaver")]
