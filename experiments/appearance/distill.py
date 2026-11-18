"""Shared Area 3 encoder for the November RGB robustness study."""

_base_ = ["../../configs/cached_dgcnn/distill.py"]

num_worker = 8
batch_size_val = 8
data = dict(
    train=dict(npoints=4096, samples_per_epoch=1152),
    val=dict(npoints=4096, samples_per_epoch=840),
    test=dict(max_points=4096),
)
