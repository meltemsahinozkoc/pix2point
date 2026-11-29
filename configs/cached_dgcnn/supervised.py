# Shared by fine-tuning and scratch: only initialization/output path differ.
import os as __os
from ditr_dgcnn.validation_policy import supervised_hooks as __supervised_hooks

_base_ = ["dataset.py"]
# Historical reference horizon, chosen from measured runtime (not convergence).
epoch = 70
eval_epoch = 70
save_path = ""  # Set by finetune.py, scratch.py, or evaluate.py.
__validation_interval = int(__os.environ.get('POST_TRAIN_VAL_INTERVAL', '0'))
evaluate = not bool(__validation_interval)
model = dict(type="CachedDGCNNSegmentor", in_channels=6, num_classes=13,
             k=20, emb_dims=1024, dropout=0.5,
             criteria=[dict(type="CrossEntropyLoss", loss_weight=1.0, ignore_index=-1)])
hooks = __supervised_hooks(__validation_interval)
