import os as __os
from ditr_dgcnn.splits import CLASS_NAMES as __class_names, load_split as __load_split

_base_ = ["runtime.py"]
__room_cache = __os.environ["S3DIS_CACHE_ROOT"]
__split_path = __os.environ["S3DIS_SPLIT"]
__split = __load_split(__split_path, require_class_names=True)
__train = sorted(__split["labeled_train"])
__val = sorted(__split["val"])
# Training validation remains fixed even when a separate evaluation selects test.
data = dict(
    num_classes=13, ignore_index=-1, names=list(__class_names),
    train=dict(type="CachedS3DISBlocks", room_cache_root=__room_cache,
               rooms=__train, split_path=__split_path, phase="finetune",
               npoints=1024, samples_per_epoch=1024, seed=0),
    val=dict(type="CachedS3DISBlocks", room_cache_root=__room_cache,
             rooms=__val, split_path=__split_path, phase="val",
             npoints=1024, samples_per_epoch=100, seed=0),
    test=dict(type="S3DISRoomFragments", room_cache_root=__room_cache,
              rooms=__val, split_path=__split_path, split="val", max_points=2048))
