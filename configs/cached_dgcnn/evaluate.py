import os as __os
import json as __json
from ditr_dgcnn.splits import load_split as __load_split

_base_ = ["supervised.py"]
__eval_split = __os.environ.get("EVAL_SPLIT", "val")
if __eval_split not in ("val", "test"):
    raise ValueError("EVAL_SPLIT must be val or test")
__split = __load_split(__os.environ["S3DIS_SPLIT"], require_class_names=True)
__rooms = sorted(__split[__eval_split])
if not __rooms:
    raise ValueError(f"Evaluation {__eval_split} split must contain at least one room")
data = dict(test=dict(rooms=__rooms, split=__eval_split))
weight = __os.environ["SEGMENTATION_CHECKPOINT"]
save_path = __os.environ["EVAL_RUN"]
if "EVALUATION_CONTEXT" in __os.environ:
    evaluation_context = __json.loads(__os.environ["EVALUATION_CONTEXT"])
