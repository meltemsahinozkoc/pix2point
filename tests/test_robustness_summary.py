"""Tiny JSON/checkpoint fixtures test aggregation; no dataset or model is loaded."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/summarize_robustness.py"
spec = importlib.util.spec_from_file_location("robustness_summary", SCRIPT)
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)

CLASSES = ["ceiling", "floor", "wall", "beam", "column", "window", "door",
           "table", "chair", "sofa", "bookcase", "board", "clutter"]


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def make_run(tmp_path, name, *, seed=0, graph="dynamic", sigma=0., oracle=False,
             kind="REAL_SCRATCH", checkpoint=None, room="Area_1/office_1", tag=""):
    path = tmp_path / name
    path.mkdir()
    evaluated = checkpoint is not None
    config = {"kind": kind, "graph_mode": graph, "geometry_k": 64, "seed": seed,
              "label_fraction": .25, "rgb_noise_std": sigma, "noise_seed": 0,
              "clean_graph_replay": oracle, "num_points": 1024, "block_size": 1.5,
              "epochs": 30, "lr": .001, "output_dir": str(path), "device": "cuda"}
    manifest = {"kind": kind, "class_names": CLASSES, "val": [room], "test": ["Area_5/office_1"],
                "train_pool": ["Area_1/office_2"], "point_index_definition": "annotation raw row",
                "evaluation_policy": "each raw point once"}
    put(path / "run.json", {"status": "complete", "kind": kind,
                           "mode": "eval" if evaluated else "train", "split": "val"})
    put(path / "config.json", config)
    put(path / "manifest.json", manifest)
    metadata = path / "cache_provenance" / room / "metadata.json"
    put(metadata, {"annotation_sha": "fixed-fixture-data", "raw_points": 100})
    put(path / "provenance.json", {"kind": kind,
        "manifest_sha256": R.file_sha(path / "manifest.json"),
        "room_metadata_sha256": {room: R.file_sha(metadata)},
        "source_sha256": {"src/baseline/runner.py": "unchanged-source"}})
    diagonal = 40 if sigma == 0 else (35 if oracle else 30)
    confusion = [[0] * 13 for _ in range(13)]
    for i in range(2):
        confusion[i][i] = diagonal
        confusion[i][1-i] = 50-diagonal
    iou = diagonal / (100-diagonal)
    per_class = [{"name": name, "iou": iou if i < 2 else None} for i, name in enumerate(CLASSES)]
    result = {"kind": kind, "graph_mode": graph, "geometry_k": 64, "rgb_noise_std": sigma,
              "noise_seed": 0, "clean_graph_replay": oracle, "class_names": CLASSES,
              "mIoU": iou, "per_class": per_class, "split": "val", "confusion": confusion,
              "rooms": [{"room_id": room, "raw_points": 100, "covered_points": 100, "coverage": 1.}],
              "counted_points": 100, "coverage_policy": "each raw point once", "epoch": 1}
    if evaluated:
        result.update(checkpoint=str(checkpoint), checkpoint_sha256=R.file_sha(checkpoint))
    else:
        (path / "best.pt").write_bytes(f"fixture checkpoint {graph} {seed} {tag}".encode())
    put(path / ("evaluation.json" if evaluated else "validation.json"), result)
    return path


def test_exact_checkpoint_pairing_and_oracle_separation(tmp_path):
    clean = make_run(tmp_path, "clean")
    noisy = make_run(tmp_path, "noisy", sigma=.1, checkpoint=clean / "best.pt")
    oracle = make_run(tmp_path, "oracle", sigma=.1, oracle=True, checkpoint=clean / "best.pt")
    rows, skipped, notes = R.collect([clean, noisy, oracle])
    assert not skipped
    assert len(rows) == 3
    for row in rows:
        assert row["clean_miou_pct"] == pytest.approx(100 * 40 / 60)
        assert row["miou_class_count"] == 2 and row["counted_points"] == 100
        assert row["drop_pp"] == pytest.approx(-row["delta_pp"])
    normal_noise = next(r for r in rows if r["sigma"] == .1 and r["row_class"] == "normal")
    replay = next(r for r in rows if r["row_class"] == "oracle_diagnostic")
    assert normal_noise["delta_pp"] < replay["delta_pp"] < 0
    aggregate, warnings = R.aggregate(rows)
    assert not aggregate  # one training seed never creates uncertainty statistics


def test_incomplete_outputs_are_loudly_omitted(tmp_path, capsys):
    clean = make_run(tmp_path, "clean")
    pending = tmp_path / "pending"
    put(pending / "run.json", {"status": "running"})
    rows, skipped, _ = R.collect([clean, pending])
    assert len(rows) == 1 and len(skipped) == 1
    assert "SKIP" in capsys.readouterr().err and skipped[0]["reason"] == "status=running"


def test_missing_clean_checkpoint_anchor_fails(tmp_path):
    clean = make_run(tmp_path, "clean")
    noisy = make_run(tmp_path, "noisy", sigma=.05, checkpoint=clean / "best.pt")
    with pytest.raises(ValueError, match="No clean endpoint for exact checkpoint"):
        R.collect([noisy])


@pytest.mark.parametrize("tamper", ["budget", "checkpoint", "coverage", "rooms", "kind", "manifest"])
def test_invalid_comparisons_fail(tmp_path, tamper):
    clean = make_run(tmp_path, "clean")
    other_checkpoint = make_run(tmp_path, "other", tag="other")
    noisy = make_run(tmp_path, "noisy", sigma=.1, checkpoint=clean / "best.pt",
                     room="Area_2/office_1" if tamper == "rooms" else "Area_1/office_1")
    if tamper == "budget":
        value = R.read_json(noisy / "config.json")
        value["label_fraction"] = 1.
        put(noisy / "config.json", value)
    elif tamper == "checkpoint":
        value = R.read_json(noisy / "evaluation.json")
        value.update(checkpoint=str(other_checkpoint / "best.pt"),
                     checkpoint_sha256=R.file_sha(other_checkpoint / "best.pt"))
        put(noisy / "evaluation.json", value)
    elif tamper == "coverage":
        value = R.read_json(noisy / "evaluation.json")
        value["rooms"][0]["covered_points"] = 99
        put(noisy / "evaluation.json", value)
    elif tamper == "kind":
        value = R.read_json(noisy / "evaluation.json")
        value["kind"] = "SYNTHETIC_SMOKE"
        put(noisy / "evaluation.json", value)
    elif tamper == "manifest":
        value = R.read_json(noisy / "manifest.json")
        value["point_index_definition"] = "whole-room row"
        put(noisy / "manifest.json", value)
    with pytest.raises(ValueError):
        R.collect([clean, noisy])


def test_real_and_synthetic_tables_are_separate_and_output_is_fresh(tmp_path):
    real = make_run(tmp_path, "real")
    synthetic = make_run(tmp_path, "synthetic", kind="SYNTHETIC_SMOKE")
    output = tmp_path / "summary"
    assert R.main(["--runs", str(real), str(synthetic), "--output", str(output)]) == 0
    payload = R.read_json(output / "summary.json")
    assert {r["kind"] for r in payload["rows"]} == {"REAL_SCRATCH", "SYNTHETIC_SMOKE"}
    text = (output / "summary.md").read_text()
    assert "## REAL_SCRATCH / normal" in text and "## SYNTHETIC_SMOKE / normal" in text
    assert not payload["aggregates"]
    assert (output / "summary.csv").exists()
    with pytest.raises(SystemExit):
        R.main(["--runs", str(real), "--output", str(output)])


def test_mean_std_requires_matched_distinct_training_seeds(tmp_path):
    runs = []
    for seed in (0, 1):
        clean = make_run(tmp_path, f"clean{seed}", seed=seed)
        noisy = make_run(tmp_path, f"noisy{seed}", seed=seed, sigma=.1, checkpoint=clean / "best.pt")
        runs.extend([clean, noisy])
    rows, _, _ = R.collect(runs)
    aggregate, _ = R.aggregate(rows)
    assert len(aggregate) == 2  # observed clean and sigma=.1 endpoints only
    assert all(r["training_seeds"] == [0, 1] and r["n_training_seeds"] == 2 for r in aggregate)
    assert all(r["miou_pct_std"] == 0 for r in aggregate)
    # A local graph method with only seed0 makes this a mismatched method comparison.
    local = make_run(tmp_path, "local0", graph="geometry_limited", seed=0)
    rows, _, _ = R.collect(runs + [local])
    aggregate, notes = R.aggregate(rows)
    assert any("unmatched" in note for note in notes)
    assert all(r["sigma"] != 0 for r in aggregate)


def test_repeated_same_checkpoint_endpoint_is_not_an_independent_seed(tmp_path):
    clean = make_run(tmp_path, "clean")
    duplicate = make_run(tmp_path, "duplicate", checkpoint=clean / "best.pt")
    rows, _, notes = R.collect([clean, duplicate])
    assert len(rows) == 1 and len(rows[0]["source_runs"]) == 2
    assert notes and not R.aggregate(rows)[0]
