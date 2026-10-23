"""Protocol tests use tiny marked NAS fixtures, never real held-out test points."""
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from baseline.common import NAS_ROOT, nas_path, read_config, write_json
from baseline.data import (CachedRooms, cache_room, evaluation_blocks, make_manifest,
                           prepare, readiness, rgb_noise_for_room, synthetic_fixture)
from baseline.runner import metric_summary, run
from data import s3dis


@pytest.fixture
def nas_fixture():
    directory = NAS_ROOT / "S3DIS/test-fixtures"
    if not NAS_ROOT.is_dir():
        pytest.skip("NAS unavailable; do not create local dataset fixtures")
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="baseline-", dir=directory) as temp:
        parent = Path(temp)
        root = parent / "raw"
        synthetic_fixture(root)
        yield parent, root


def config_for(parent, root, output):
    config = json.loads((REPO / "configs_exp/nick-baseline/synthetic-smoke.json").read_text())
    config.update(data_root=str(root), cache_root=str(parent / "cache"), output_dir=str(output),
                  num_points=32, batch_size=2, epochs=1, steps_per_epoch=1, k=4, emb_dims=32)
    return config


def test_split_is_replayable_disjoint_and_budgets_nested():
    rows = [{"area": f"Area_{a}", "room": f"office_{r}", "annotated": True}
            for a in range(1, 7) for r in range(7)]
    manifest = make_manifest(rows, 5, .2)
    assert manifest == make_manifest(rows[::-1], 5, .2)
    train, val, test = [set(manifest[key]) for key in ("train_pool", "val", "test")]
    assert train and val and test
    assert not train & val and not train & test and not val & test
    assert all(p.startswith("Area_5/") for p in test)
    assert all(not p.startswith("Area_5/") for p in train | val)
    assert manifest["label_subsets"]["0.25"] == manifest["train_pool"][:7]
    assert set(manifest["label_subsets"]["0.25"]) < set(manifest["label_subsets"]["1.0"])
    assert manifest != make_manifest(rows, 6, .2)


def test_sparse_inventory_and_nas_storage_policy(nas_fixture, tmp_path):
    parent, root = nas_fixture
    assert readiness(root)["geometry_ready"]
    assert not readiness(root)["registered_2d_correspondence_ready"]
    assert not readiness(parent / "missing")["geometry_ready"]
    with pytest.raises(ValueError, match="must be under"):
        nas_path(tmp_path)
    bad_room = root / "Area_1/missing_whole_room"
    bad_room.mkdir()
    report = readiness(root)
    assert not report["geometry_ready"]
    assert report["invalid_room_directories"] == ["Area_1/missing_whole_room"]


def test_cache_preserves_annotation_indices_and_source_change_fails(nas_fixture):
    parent, root = nas_fixture
    cache = parent / "cache"
    cache_room(root, cache, "Area_1/office_1")
    store = CachedRooms(cache)
    room = store.get("Area_1/office_1")
    metadata = json.loads((cache / "rooms/Area_1/office_1/metadata.json").read_text())
    assert metadata["annotation_offsets"] == [0, 23, 46, 69]
    assert isinstance(room.xyz, np.memmap)
    sample, labels, info = s3dis.make_sample(room, n=32, voxel=.02, seed=6)
    ids = info["indices"]
    assert np.array_equal(labels, room.labels[ids])
    assert np.allclose(sample[:, :3] + info["origin"], room.xyz[ids], atol=1e-6)
    for raw in ids:
        object_id = np.searchsorted(metadata["annotation_offsets"], raw, side="right") - 1
        source = root / "Area_1/office_1/Annotations" / (metadata["objects"][object_id] + ".txt")
        row = raw - metadata["annotation_offsets"][object_id]
        assert np.allclose(room.xyz[raw], s3dis.read_xyzrgb(source)[row, :3])
    assert not s3dis.compare_to_whole_room(room, root)["same_order"]
    # Byte change must invalidate existing cache, even if TXT still parses.
    source = root / "Area_1/office_1/Annotations/chair_1.txt"
    source.write_text(source.read_text() + "\n")
    with pytest.raises(ValueError, match="source changed"):
        cache_room(root, cache, "Area_1/office_1")


def test_strict_parse_does_not_repair_corrupt_rows(nas_fixture):
    parent, root = nas_fixture
    source = root / "Area_1/office_1/Annotations/chair_1.txt"
    source.write_text("0 0 0 255 0 corrupt\n")
    with pytest.raises(ValueError, match=r"chair_1\.txt:1"):
        cache_room(root, parent / "cache", "Area_1/office_1")
    assert not (parent / "cache/rooms/Area_1/office_1").exists()


def test_all_point_blocks_cover_once_and_ignore_padding(nas_fixture):
    _, root = nas_fixture
    room = s3dis.load_room(root, "Area_1", "office_1")
    first = list(evaluation_blocks(room, n=17, block=1.5))
    second = list(evaluation_blocks(room, n=17, block=1.5))
    covered = np.concatenate([indices[mask] for _, _, indices, mask in first])
    assert sorted(covered.tolist()) == list(range(len(room)))
    assert sum(len(mask) for _, _, _, mask in first) > len(room)
    for (features, labels, indices, mask), other in zip(first, second):
        assert all(np.array_equal(a, b) for a, b in zip((features, labels, indices, mask), other))
        assert np.array_equal(labels[mask], room.labels[indices[mask]])
        assert features.shape == (17, 6)
        assert features[:, 3:].min() >= 0 and features[:, 3:].max() <= 1


def test_absent_class_metric_policy():
    confusion = np.zeros((13, 13), np.int64)
    confusion[0, 0] = 2
    confusion[0, 1] = 2
    confusion[1, 1] = 2
    # class0 IoU=.5, class1 IoU=.5; truly absent classes excluded.
    metrics = metric_summary(confusion)
    assert metrics["mIoU"] == .5
    assert metrics["point_accuracy"] == pytest.approx(4 / 6)
    assert metrics["per_class"][2]["iou"] is None
    confusion[0, 2] = 1  # predicted-only class must lower mIoU, not be dropped.
    metrics = metric_summary(confusion)
    assert metrics["per_class"][2]["iou"] == 0
    assert metrics["mIoU"] == pytest.approx((.4 + .5 + 0) / 3)


def test_prepare_train_checkpoint_eval_and_exclusive_output(nas_fixture, tmp_path):
    parent, root = nas_fixture
    config = config_for(parent, root, tmp_path / "train")
    path = tmp_path / "config.json"
    write_json(path, config)
    config = read_config(path)
    manifest_path = prepare(config)
    manifest = json.loads(manifest_path.read_text())
    assert not (parent / "cache/rooms/Area_5").exists()
    assert set(manifest["val"]).isdisjoint(manifest["label_subsets"]["0.25"])
    output = run(path, config)
    row = json.loads((output / "epochs.jsonl").read_text().splitlines()[0])
    assert np.isfinite(row["train_loss"])
    assert row["kind"] == "SYNTHETIC_SMOKE"
    assert all(r["coverage"] == 1 for r in row["val"]["rooms"])
    assert row["val"]["graph_mode"] == "dynamic" and row["val"]["rgb_noise_std"] == 0
    assert row["val"]["counted_points"] == 5 * 69
    assert (output / "best.pt").exists() and (output / "last.pt").exists()
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["seed"] == 0 and provenance["source_sha256"]["src/models/dgcnn.py"]
    with pytest.raises(FileExistsError):
        run(path, config)
    evaluation_config = {**config, "output_dir": str(tmp_path / "eval")}
    evaluation = run(path, evaluation_config, checkpoint=output / "best.pt")
    result = json.loads((evaluation / "evaluation.json").read_text())
    assert result["kind"] == "SYNTHETIC_SMOKE"
    assert result["counted_points"] == 5 * 69
    assert result["confusion"] == row["val"]["confusion"]
    with pytest.raises(ValueError, match="Final Area_5"):
        run(path, config, checkpoint=output / "best.pt", split="test")
    changed_graph = {**config, "graph_mode": "static_xyz", "output_dir": str(tmp_path / "bad_graph")}
    with pytest.raises(ValueError, match="Checkpoint/config mismatch: graph_mode"):
        run(path, changed_graph, checkpoint=output / "best.pt")
    corrupted_training = {**config, "rgb_noise_std": .1, "output_dir": str(tmp_path / "bad_train")}
    with pytest.raises(ValueError, match="training must be clean"):
        run(path, corrupted_training)
    corrupted_eval = {**config, "rgb_noise_std": .1, "output_dir": str(tmp_path / "corrupted")}
    corruption_output = run(path, corrupted_eval, checkpoint=output / "best.pt")
    corruption = json.loads((corruption_output / "evaluation.json").read_text())
    assert corruption["rgb_noise_std"] == .1 and corruption["noise_seed"] == 0
    assert corruption["counted_points"] == result["counted_points"]
    replay_config = {**corrupted_eval, "clean_graph_replay": True, "output_dir": str(tmp_path / "oracle")}
    replay_output = run(path, replay_config, checkpoint=output / "best.pt")
    replay_result = json.loads((replay_output / "evaluation.json").read_text())
    assert replay_result["clean_graph_replay"] is True
    assert "ORACLE DIAGNOSTIC" in replay_result["graph_replay_note"]
    assert replay_result["counted_points"] == result["counted_points"]
    with pytest.raises(ValueError, match="eval-only oracle"):
        run(path, {**config, "clean_graph_replay": True, "output_dir": str(tmp_path / "bad_replay")})
    spoofed = {**config, "kind": "REAL_SCRATCH"}
    write_json(path, spoofed)
    with pytest.raises(ValueError, match="Synthetic data"):
        read_config(path)


def test_corruption_bound_to_raw_point_not_chunk_size_or_padding(nas_fixture):
    _, root = nas_fixture
    room = s3dis.load_room(root, "Area_1", "office_1")
    noise = rgb_noise_for_room("Area_1/office_1", len(room), noise_seed=3)
    assert np.array_equal(noise, rgb_noise_for_room("Area_1/office_1", len(room), 3))
    assert not np.array_equal(noise, rgb_noise_for_room("Area_2/office_1", len(room), 3))
    assert not np.array_equal(noise, rgb_noise_for_room("Area_1/office_1", len(room), 4))
    by_size = []
    for n in (17, 32):
        colors = np.zeros((len(room), 3), np.float32)
        clean = list(evaluation_blocks(room, n, block=1.5))
        noisy = list(evaluation_blocks(room, n, block=1.5, rgb_noise_std=.1, noise_seed=3))
        for (base, labels, ids, mask), (perturbed, noisy_labels, noisy_ids, noisy_mask) in zip(clean, noisy):
            assert np.array_equal(base[:, :3], perturbed[:, :3])
            assert np.array_equal(labels, noisy_labels)
            assert np.array_equal(ids, noisy_ids) and np.array_equal(mask, noisy_mask)
            expected = np.clip(base[:, 3:] + .1 * noise[ids], 0, 1)
            assert np.array_equal(perturbed[:, 3:], expected)
            colors[ids[mask]] = perturbed[mask, 3:]
            for raw in np.unique(ids):
                assert np.all(perturbed[ids == raw, 3:] == perturbed[ids == raw, 3:][0])
        by_size.append(colors)
    assert np.array_equal(*by_size)


def test_eval_chunks_sample_the_tile_instead_of_coordinate_strips():
    x, y = np.meshgrid(np.arange(16), np.arange(16))
    xyz = np.column_stack([x.ravel(), y.ravel(), np.zeros(256)]).astype(float)
    room = s3dis.Room("Area_1", "grid_fixture", xyz, np.zeros((256, 3), np.uint8),
                      np.zeros(256, np.int64), np.zeros(256, np.int32))
    blocks = list(evaluation_blocks(room, n=64, block=20))
    first_indices = blocks[0][2][blocks[0][3]]
    # Coordinate sorting alone would put each chunk in a four-column strip.
    assert np.ptp(room.xyz[first_indices, 0]) > 10
    assert np.ptp(room.xyz[first_indices, 1]) > 10
    assert np.array_equal(np.sort(np.concatenate([b[2][b[3]] for b in blocks])), np.arange(256))
