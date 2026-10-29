import os as __os

_base_ = ["supervised.py"]
weight = __os.environ["SEGMENTATION_CHECKPOINT"]
save_path = __os.environ["EVAL_RUN"]
