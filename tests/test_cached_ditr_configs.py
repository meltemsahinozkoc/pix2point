"""The supervised control changes initialization, not the training protocol."""
import json
import os
from pathlib import Path
from unittest.mock import patch

from pointcept.utils.config import Config
from ditr_dgcnn._vendor.data.s3dis import CLASSES

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs/cached_dgcnn"


def config(name, tmp_path):
    # Locate the actual upstream source already supplied on PYTHONPATH by the test command.
    import pointcept
    upstream = Path(pointcept.__file__).resolve().parents[1]
    env = {"DITR_ROOT": str(upstream), "S3DIS_CACHE_ROOT": str(tmp_path / "source with spaces"),
           "S3DIS_SPLIT": str(CONFIGS / "area3_18train_5val.json"),
           "DISTILL_RUN": str(tmp_path / "distill"), "FINETUNE_RUN": str(tmp_path / "finetune"),
           "SCRATCH_RUN": str(tmp_path / "scratch"), "EVAL_RUN": str(tmp_path / "evaluate"),
           "ALIGNED_INDEX": str(tmp_path / "index.json"),
           "SEGMENTATION_CHECKPOINT": str(tmp_path / "model_best.pth")}
    with patch.dict(os.environ, env, clear=True):
        return Config.fromfile(str(CONFIGS / f"{name}.py"))._cfg_dict.to_dict()


def test_scratch_and_finetune_have_identical_supervised_settings(tmp_path):
    fine, scratch = config("finetune", tmp_path), config("scratch", tmp_path)
    assert fine.pop("save_path") != scratch.pop("save_path")
    loaders = [h for h in fine["hooks"] if h["type"] == "CachedEncoderLoader"]
    assert loaders == [{"type": "CachedEncoderLoader", "path": None}]
    fine["hooks"] = [h for h in fine["hooks"] if h["type"] != "CachedEncoderLoader"]
    assert fine == scratch
    assert scratch["data"]["train"]["phase"] == "finetune"
    assert "teacher_index" not in scratch["data"]["train"]
    assert scratch["weight"] is None and scratch["resume"] is False


def test_all_stages_share_exact_room_and_class_protocol(tmp_path):
    split = json.loads((CONFIGS / "area3_18train_5val.json").read_text())
    assert len(split["train_pool"]) == 18 and len(split["val"]) == 5
    assert split["class_names"] == CLASSES
    assert split["val"] == ["Area_3/hallway_4", "Area_3/hallway_5", "Area_3/lounge_2",
                            "Area_3/office_9", "Area_3/storage_2"]
    assert not set(split["train_pool"]) & set(split["val"])
    assert split["test"] == []
    for name in ("distill", "finetune", "scratch", "evaluate"):
        cfg = config(name, tmp_path)
        assert cfg["data"]["train"]["rooms"] == sorted(split["train_pool"])
        assert cfg["data"]["val"]["rooms"] == sorted(split["val"])
        assert cfg["data"]["test"]["rooms"] == sorted(split["val"])
        assert cfg["data"]["names"] == CLASSES
        assert cfg["epoch"] == cfg["eval_epoch"]
        assert cfg["hooks"][0] == {"type": "CheckpointLoader", "strict": True}
    assert config("distill", tmp_path)["epoch"] == 47
    assert config("scratch", tmp_path)["epoch"] == 70


def test_evaluation_requires_no_encoder_or_training_output_environment(tmp_path):
    import pointcept
    env = {"DITR_ROOT": str(Path(pointcept.__file__).resolve().parents[1]),
           "S3DIS_CACHE_ROOT": str(tmp_path), "S3DIS_SPLIT": str(CONFIGS / "area3_18train_5val.json"),
           "SEGMENTATION_CHECKPOINT": str(tmp_path / "checkpoint.pth"), "EVAL_RUN": str(tmp_path / "eval")}
    with patch.dict(os.environ, env, clear=True):
        cfg = Config.fromfile(str(CONFIGS / "evaluate.py"))
    assert cfg.weight == env["SEGMENTATION_CHECKPOINT"]
    assert all(h["type"] != "CachedEncoderLoader" for h in cfg.hooks)
