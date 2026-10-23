"""Graph diagnostic contracts; only marked tiny NAS fixtures, no real training."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
spec = importlib.util.spec_from_file_location("graph_diagnostics", REPO / "scripts/diagnose_graph_robustness.py")
diagnostic = importlib.util.module_from_spec(spec)
spec.loader.exec_module(diagnostic)
from baseline.common import NAS_ROOT, read_config, sha256, write_json
from baseline.data import TRAIN_AREAS, evaluation_blocks, prepare, synthetic_fixture
from data import s3dis
from models.graph_variants import DGCNNSegWithGraphPolicy


def _manifest():
    return {"train_pool": [a + "/train" for a in TRAIN_AREAS],
            "val": [a + "/" + room for a in TRAIN_AREAS for room in ("z", "b", "a")],
            "test": ["Area_5/test"]}


def test_room_selection_is_sorted_validation_only_without_test_access():
    manifest = _manifest()
    expected = [a + "/" + room for a in TRAIN_AREAS for room in ("a", "b")]
    assert diagnostic.select_validation_rooms(manifest, 2) == expected
    manifest["val"].reverse()
    assert diagnostic.select_validation_rooms(manifest, 2) == expected
    manifest["val"].append("Area_5/leak")
    with pytest.raises(ValueError, match="never include Area_5"):
        diagnostic.select_validation_rooms(manifest, 2)
    manifest = _manifest()
    manifest["train_pool"].append(manifest["val"][0])
    with pytest.raises(ValueError, match="overlap"):
        diagnostic.select_validation_rooms(manifest, 2)


def test_full_block_selection_ignores_labels_and_padded_chunks():
    rng = np.random.default_rng(8)
    xyz = rng.uniform(0, 1, (21, 3)).astype(np.float32)
    room = s3dis.Room("Area_1", "fixed", xyz, np.zeros((21, 3), np.uint8),
                      np.arange(21) % 13, np.zeros(21, np.int32))
    selected = list(diagnostic.selected_full_blocks(room, 8, 100, 2))
    assert len(selected) == 2
    assert [b[0] for b in selected] == [0, 1]
    assert all(len(np.unique(b[3])) == 8 for b in selected)
    all_blocks = list(evaluation_blocks(room, 8, 100))
    assert len(all_blocks) == 3 and not all_blocks[-1][3].all()
    room.labels[:] = 12
    changed = list(diagnostic.selected_full_blocks(room, 8, 100, 20))
    assert len(changed) == 2
    assert all(np.array_equal(a[3], b[3]) for a, b in zip(selected, changed))


def test_edge_purity_removes_self_and_counts_edges_not_queries():
    labels = torch.tensor([[0, 0, 1]])
    graphs = torch.tensor([[[0, 1], [1, 2], [2, 0]]])
    assert diagnostic.semantic_edge_counts(labels, graphs) == {"same_label_edges": 1, "nonself_edges": 3}
    assert diagnostic.semantic_edge_counts(labels, torch.arange(3)[None, :, None]) == {
        "same_label_edges": 0, "nonself_edges": 0}


def test_checkpoint_model_and_manifest_validation():
    config = {"graph_mode": "dynamic", "kind": "REAL_SCRATCH", "data_root": "/x",
              "split_seed": 2, "val_fraction": .1, "output_dir": "/y", "device": "cpu"}
    manifest = {key: config[key] for key in ("data_root", "kind", "split_seed", "val_fraction")}
    saved = {"config": config.copy(), "kind": "REAL_SCRATCH", "manifest_sha256": "abc"}
    diagnostic._validate_checkpoint(saved, config, manifest, "abc")
    with pytest.raises(ValueError, match="manifest mismatch"):
        diagnostic._validate_checkpoint(saved, config, manifest, "bad")
    with pytest.raises(ValueError, match="graph_mode"):
        diagnostic._validate_checkpoint(saved, {**config, "graph_mode": "static_xyz"}, manifest, "abc")


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_synthetic_checkpoint_diagnostic_end_to_end(device, tmp_path):
    if not NAS_ROOT.is_dir():
        pytest.skip("NAS unavailable; never write dataset fixtures locally")
    fixture_root = NAS_ROOT / "S3DIS/test-fixtures"
    fixture_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="graph-diagnostic-", dir=fixture_root) as temporary:
        parent = Path(temporary)
        root = parent / "raw"
        synthetic_fixture(root)
        config = json.loads((REPO / "configs_exp/nick-baseline/synthetic-smoke.json").read_text())
        config.update(data_root=str(root), cache_root=str(parent / "cache"), output_dir=str(tmp_path / "unused"),
                      num_points=16, block_size=100., k=4, geometry_k=8, emb_dims=16, device=device)
        config_file = tmp_path / "config.json"
        write_json(config_file, config)
        config = read_config(config_file)
        manifest_file = prepare(config)
        model = DGCNNSegWithGraphPolicy(k=4, geometry_k=8, emb_dims=16, dropout=config["dropout"])
        checkpoint = tmp_path / "random.pt"
        torch.save({"model": model.state_dict(), "config": config, "kind": config["kind"],
                    "manifest_sha256": sha256(manifest_file), "epoch": 0}, checkpoint)
        output = tmp_path / "diagnostic"
        diagnostic.run_diagnostics(checkpoint, config_file, output, device, 1, 1, (0., .1))
        run = json.loads((output / "run.json").read_text())
        assert run["status"] == "complete" and run["selected_blocks"] == 5
        summary = json.loads((output / "summary.json").read_text())
        assert summary["kind"] == "SYNTHETIC_SMOKE" and "not full-room" in summary["scope"]
        assert len(summary["rows"]) == 6
        for row in summary["rows"]:
            assert row["sample_points"] == 5 * 16 and row["blocks"] == 5
            assert row["valid_queries"] == 5 * 16
            if row["noise_std"] == 0 or row["layer"] == "layer1":
                assert row["neighbor_jaccard"] == 1
                assert row["clean_edge_purity"] == row["noisy_edge_purity"]
        provenance = json.loads((output / "provenance.json").read_text())
        assert provenance["checkpoint_sha256"] == sha256(checkpoint)
        assert provenance["manifest_sha256"] == sha256(manifest_file)
        assert len(provenance["room_metadata"]) == 5
        selected = json.loads((output / "selected_points.json").read_text())
        assert all(not room["room_id"].startswith("Area_5/") for room in selected)
        assert all(len(room["blocks"][0]["raw_point_indices"]) == 16 for room in selected)
        assert not (parent / "cache/rooms/Area_5").exists()
        assert (output / "summary.csv").exists() and (output / "REPORT.md").exists()
        with pytest.raises(FileExistsError):
            diagnostic.run_diagnostics(checkpoint, config_file, output)
