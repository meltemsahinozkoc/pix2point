import hashlib
import json
import os
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from experiments.appearance import train


@pytest.fixture(scope="module")
def runtime():
    root = os.environ.get("DITR_ROOT")
    if not root:
        pytest.skip("Set DITR_ROOT to exercise the registered Pointcept dataset")
    train.bootstrap(root)
    from experiments.appearance import train_blocks
    return train_blocks


def test_historical_supervised_rooms():
    split = train.load_split(train.HERE / "split.json", require_class_names=True)
    selected = train.select_labeled_rooms(split["train_pool"], 25, subset_seed=0)
    # Ordered room IDs from the resolved November training config.
    assert hashlib.sha256("\n".join(selected).encode()).hexdigest() == (
        "423c3ba5c7ce007ea033f498f4365ea0e8d9e7380e5715b43763cee7816cb13f"
    )
    assert len(selected) == 41
    assert len(split["val"]) == 42
    assert set(selected).isdisjoint(split["val"] + split["test"])


def test_matched_recipe(runtime, tmp_path, monkeypatch):
    for key in ("S3DIS_SPLIT", "S3DIS_CACHE_ROOT", "SCRATCH_RUN", "FINETUNE_RUN", "DISTILLED_ENCODER"):
        monkeypatch.setenv(key, "")
    split = train.load_split(train.SPLIT, require_class_names=True)
    for i, room in enumerate(split["train_pool"] + split["val"]):
        base = tmp_path if i % 2 else tmp_path / "rooms"
        path = base / room
        path.mkdir(parents=True)
        (path / "metadata.json").write_text("{}")
    args = SimpleNamespace(rooms=tmp_path, split=train.HERE / "split.json", output=tmp_path / "run",
                           initialization="scratch", encoder=None, budget=25, seed=2,
                           augmentation="off", smoke_steps=0)
    scratch = train.build_config(args)
    args.encoder = tmp_path / "encoder.pth"
    args.encoder.write_bytes(b"encoder fixture")
    args.initialization, args.augmentation = "finetune", "on"
    finetune = train.build_config(args)

    assert scratch.data.train.rooms == finetune.data.train.rooms
    assert scratch.model == finetune.model and scratch.optimizer == finetune.optimizer
    assert scratch.scheduler == finetune.scheduler
    assert scratch.data.val == finetune.data.val and scratch.data.val.seed == 0
    assert scratch.epoch == scratch.eval_epoch == 70
    assert scratch.data.train.samples_per_epoch == 2624 and scratch.data.val.samples_per_epoch == 840
    assert scratch.data.train.npoints == scratch.data.val.npoints == scratch.data.test.max_points == 4096
    assert scratch.num_worker == scratch.batch_size == scratch.batch_size_val == 8
    assert finetune.hooks[1]["type"] == "CachedEncoderLoader" and finetune.hooks[1]["path"] == str(args.encoder)
    args.budget = 100
    assert train.build_config(args).data.train.samples_per_epoch == 10368
    args.smoke_steps = 2
    smoke = train.build_config(args)
    assert (smoke.epoch, smoke.data.train.samples_per_epoch, smoke.data.val.samples_per_epoch) == (1, 16, 8)
    args.split = tmp_path / "different_rooms.json"
    alternate = json.loads(train.SPLIT.read_text())
    alternate["val"].reverse()
    args.split.write_text(json.dumps(alternate))
    with pytest.raises(ValueError, match="same room lists"):
        train.build_config(args)
    args.split = train.SPLIT
    args.rooms = tmp_path / "empty"
    with pytest.raises(FileNotFoundError, match="Missing prepared room"):
        train.build_config(args)


def test_color_transform_keeps_geometry_and_global_rng(runtime):
    features = torch.full((4, 6), .4)
    original = features.clone()
    rng = np.random.get_state()
    torch_state = torch.get_rng_state()
    observed = set()
    for token in range(32):
        actual, applied = runtime.augmented_features(features, 0, token, 7)
        replay, _ = runtime.augmented_features(features, 0, token, 7)
        assert torch.equal(actual, replay)
        assert torch.equal(actual[:, :3], features[:, :3])
        observed.add(applied)
    assert observed == {False, True}
    assert torch.equal(features, original)
    assert torch.equal(torch.get_rng_state(), torch_state)
    current = np.random.get_state()
    assert current[0] == rng[0] and current[2:] == rng[2:]
    np.testing.assert_array_equal(current[1], rng[1])
