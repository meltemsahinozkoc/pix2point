import os as __os
from ditr_dgcnn.validation_policy import supervised_hooks as __supervised_hooks

_base_ = ["supervised.py"]
save_path = __os.environ["FINETUNE_RUN"]
hooks = __supervised_hooks(int(__os.environ.get('POST_TRAIN_VAL_INTERVAL', '0')),
                          transfer=True, encoder_path=__os.environ.get('DISTILLED_ENCODER'))
