# Requires the pinned official checkout at ../ditr (see docs/ditr_baseline.md).
# Keep upstream architecture, augmentations, and training schedule.
_base_ = ["../../../ditr/configs/s3dis/semseg-pt-v3m1-0-ppt-ft.py"]

seed = 0
resume = False
num_worker = 8
wandb_project = None
weight = '/home/nas3/user/wooseok/DB/DITR/checkpoints/scan-structured-distill/model_last.pth'
save_path = "/home/nas3/user/wooseok/DB/DITR/runs/s3dis-dditr-ft-seed0"
data_root = "/home/nas3/user/wooseok/DB/DITR/processed/s3dis"
data = dict(
    train=dict(data_root=data_root),
    val=dict(data_root=data_root),
    test=dict(data_root=data_root),
)
