import os as __os

_base_ = [__os.path.join(__os.environ["DITR_ROOT"], "configs/_base_/default_runtime.py")]
seed = 0
num_worker = 2  # Upstream DataLoader uses persistent_workers=True; keep >= 1.
batch_size = 8
batch_size_val = 2
batch_size_test = 1
sync_bn = False
enable_amp = False
mix_prob = 0
empty_cache = False
train = dict(type="CachedTrainer")
test = dict(type="SemSegTester", verbose=True)
optimizer = dict(type="AdamW", lr=0.001, weight_decay=0.0001)
scheduler = dict(type="CosineAnnealingLR", eta_min=0.00001)
clip_grad = 1.0
