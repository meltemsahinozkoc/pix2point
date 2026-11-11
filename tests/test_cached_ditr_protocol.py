"""Synthetic complete-inventory folds, local receipts, and portable aggregation."""
import copy
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from ditr_dgcnn.metrics import summarize_predictions
from ditr_dgcnn.protocol import (
    aggregate_metrics, create_protocol, evaluation_policy, pretraining_sha256, sha256,
    teacher_policy, validate_evaluation_context,
)
from ditr_dgcnn.splits import (
    AREA_COUNTS, CLASS_NAMES, S3DIS_ROOMS, load_split, object_sha256,
    select_labeled_rooms, source_inventory_sha256, validate_room_inventory, validate_split,
)


def _json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True))


def _teacher_evidence():
    config = dict(model_repo="facebookresearch/dinov2:7764ea0f912e53c92e82eb78a2a1631e92725fc8",
                  model_name="dinov2_vits14", image_size=518, patch_size=14, feature_dim=384,
                  depth_scale=512, depth_tolerance_m=.2,
                  aggregation="average valid view features, then L2 normalize", storage_dtype="float16")
    teacher = dict(model=config["model_name"], repository=config["model_repo"],
                   checkpoint_sha256="a" * 64, requires_grad=False, eval_mode=True,
                   input_size=[518, 518], patch_size=14, feature_dim=384,
                   normalization=dict(mean=[.485, .456, .406], std=[.229, .224, .225]),
                   image_transform="PIL RGB, bicubic square resize, no crop/pad/augmentation",
                   pixel_to_feature="2*(uv+0.5)/original_WH-1; bilinear grid_sample; align_corners=False; border")
    return dict(config=config, teacher=teacher)


@pytest.fixture(scope="module")
def assets(tmp_path_factory):
    root = tmp_path_factory.mktemp("protocol-assets")
    source = root / "source with spaces"
    index_path = root / "teacher index.json"
    no_views = {"Area_3/hallway_5", "Area_5/office_1"}
    records = []
    for room in S3DIS_ROOMS:
        n = int(room[5]) + 1
        directory = source / room
        directory.mkdir(parents=True)
        arrays = dict(xyz=np.zeros((n, 3), np.float64), rgb=np.zeros((n, 3), np.uint8),
                      labels=np.arange(n, dtype=np.int64) % 13, instance=np.zeros(n, np.int32))
        for name, value in arrays.items():
            np.save(directory / f"{name}.npy", value)
        source_hashes = {f"{name}.npy": sha256(directory / f"{name}.npy") for name in arrays}
        metadata = dict(source=dict(room_id=room, source_root=str(source)), num_points=n,
                        class_names=CLASS_NAMES, cache_sha256=source_hashes)
        _json(directory / "metadata.json", metadata)
        source_digest = sha256(directory / "metadata.json")
        row = dict(room_id=room, room_cache=str(directory), num_points=n, source_metadata_sha256=source_digest)
        if room in no_views:
            row.update(status="NO_REGISTERED_VIEWS", num_views=0, valid_points=0, coverage=0.0,
                       reason="No registered paired views for this room")
        else:
            target = root / "teacher" / room
            target.mkdir(parents=True)
            features = np.zeros((n, 384), np.float16)
            features[:, 0] = 1
            targets = dict(teacher_features=features, point_ids=np.arange(n, dtype=np.int32),
                           valid_mask=np.ones(n, bool), view_counts=np.ones(n, np.uint16))
            for name, value in targets.items():
                np.save(target / f"{name}.npy", value)
            teacher = dict(schema_version=1, room_id=room, num_points=n, valid_points=n, num_views=1,
                           feature_dim=384, source_metadata_sha256=source_digest,
                           source_room_sha256=source_hashes,
                           **_teacher_evidence(),
                           artifact_sha256={f"{name}.npy": sha256(target / f"{name}.npy") for name in targets})
            _json(target / "metadata.json", teacher)
            metadata_digest = sha256(target / "metadata.json")
            verification = dict(status="PASS", room_id=room, num_points=n, valid_points=n,
                                num_views=1, counts_match=True, metadata_sha256=metadata_digest)
            _json(target / "verification.json", verification)
            row.update(status="VERIFIED", num_views=1, valid_points=n, coverage=1.0, root=str(target),
                       metadata_sha256=metadata_digest, verification_sha256=sha256(target / "verification.json"))
        records.append(row)
    index = dict(schema_version=1, complete=True, rooms=records)
    _json(index_path, index)
    return SimpleNamespace(source=source, index=index_path, rows=records, no_views=no_views)


def scoped_index(assets, areas):
    rows = copy.deepcopy(assets.rows)
    for row in rows:
        if int(row["room_id"][5]) not in areas:
            for field in ("root", "metadata_sha256", "verification_sha256"):
                row.pop(field, None)
            row.update(status="NOT_REQUESTED", valid_points=0, coverage=0.0,
                       reason="Area is outside the requested cache Areas")
    return dict(schema_version=1, complete=True, requested_areas=areas, rooms=rows)


@pytest.fixture(scope="module")
def manifests(assets):
    return {area: create_protocol(assets.source, assets.index, test_area=area) for area in AREA_COUNTS}


def test_all_six_folds_have_exact_membership_and_explicit_teacher_exclusions(manifests):
    assert len(validate_room_inventory(S3DIS_ROOMS)) == 272
    for area, manifest in manifests.items():
        split = validate_split(manifest, require_class_names=True)
        assert set(split) == {"train_pool", "val", "test", "distill_train", "labeled_train"}
        assert len(split["train_pool"]) == 272 - AREA_COUNTS[area]
        assert split["labeled_train"] == sorted(split["train_pool"])
        assert manifest["protocol"]["label_budget"] == dict(percent=100, seed=0)
        assert len(split["val"]) == len(split["test"]) == AREA_COUNTS[area]
        assert split["val"] == split["test"]
        assert not set(split["train_pool"]) & set(split["test"])
        excluded = {row["room_id"] for row in manifest["distill_exclusions"]}
        assert excluded == set(split["train_pool"]) - set(split["distill_train"])
        assert all(row["reason"] == "NO_REGISTERED_VIEWS" for row in manifest["distill_exclusions"])
    assert len(manifests[5]["train_pool"]) == 204
    assert len(manifests[5]["test"]) == 68
    assert manifests[5]["distill_exclusions"] == [dict(room_id="Area_3/hallway_5", reason="NO_REGISTERED_VIEWS")]


@pytest.mark.parametrize("area", range(1, 7))
def test_requested_training_areas_preserve_both_budgets_and_full_holdout(assets, manifests, tmp_path, area):
    index = tmp_path / "index.json"
    _json(index, scoped_index(assets, [other for other in AREA_COUNTS if other != area]))
    full = create_protocol(assets.source, index, test_area=area)
    quarter = create_protocol(assets.source, index, test_area=area, label_percent=25)
    assert len(full["source_rooms"]) == 272
    for group in ("train_pool", "test", "val", "distill_train", "distill_exclusions"):
        assert full[group] == manifests[area][group]
    assert quarter["distill_train"] == full["distill_train"]
    assert len(quarter["labeled_train"]) == (len(full["train_pool"]) + 3) // 4
    assert pretraining_sha256(quarter) == pretraining_sha256(full)


def test_unrequested_training_area_cannot_become_a_no_view_exclusion(assets, tmp_path):
    index = tmp_path / "index.json"
    _json(index, scoped_index(assets, [1, 2, 3, 4]))
    for percent in (25, 100):
        with pytest.raises(ValueError, match="Training room was NOT_REQUESTED"):
            create_protocol(assets.source, index, test_area=5, label_percent=percent)


@pytest.mark.parametrize("change", ["missing-scope", "duplicate-area", "root", "receipt", "missing-reason"])
def test_unrequested_records_require_honest_scope_and_no_teacher_root(assets, tmp_path, change):
    value = scoped_index(assets, [1, 2, 3, 4, 6])
    row = next(row for row in value["rooms"] if row["status"] == "NOT_REQUESTED")
    if change == "missing-scope":
        value.pop("requested_areas")
    elif change == "duplicate-area":
        value["requested_areas"].append(1)
    elif change == "root":
        row["root"] = "/unrequested/teacher"
    elif change == "receipt":
        row["metadata_sha256"] = "a" * 64
    else:
        row.pop("reason")
    index = tmp_path / "index.json"
    _json(index, value)
    with pytest.raises(ValueError):
        create_protocol(assets.source, index)


def test_both_label_budgets_all_folds_preserve_pretraining(assets, manifests):
    for area, full in manifests.items():
        quarter = create_protocol(assets.source, assets.index, test_area=area, label_percent=25, subset_seed=19)
        selected = validate_split(quarter)["labeled_train"]
        assert len(selected) == (len(full["train_pool"]) + 3) // 4
        assert selected == select_labeled_rooms(full["train_pool"], 25, 19)
        assert set(selected) < set(full["train_pool"])
        assert not set(selected) & set(full["test"])
        assert quarter["distill_train"] == full["distill_train"]
        assert pretraining_sha256(quarter) == pretraining_sha256(full)
        assert object_sha256(quarter) != object_sha256(full)
    assert len(select_labeled_rooms(manifests[5]["train_pool"], 25, 19)) == 51


def test_pretraining_identity_excludes_subset_seed_but_binds_source_and_teacher(assets, manifests):
    original = manifests[5]
    quarter = create_protocol(assets.source, assets.index, label_percent=25, subset_seed=1)
    another = create_protocol(assets.source, assets.index, label_percent=25, subset_seed=2)
    assert quarter["labeled_train"] != another["labeled_train"]
    assert pretraining_sha256(quarter) == pretraining_sha256(another) == pretraining_sha256(original)
    changed = copy.deepcopy(original)
    changed["source_rooms"][changed["train_pool"][0]]["cache_sha256"]["rgb.npy"] = "0" * 64
    changed["protocol"]["source_inventory_sha256"] = source_inventory_sha256(changed["source_rooms"])
    assert pretraining_sha256(changed) != pretraining_sha256(original)
    for field in ("teacher_inventory_sha256", "teacher_policy"):
        changed = copy.deepcopy(original)
        if field == "teacher_policy":
            changed["protocol"][field]["checkpoint_sha256"] = "b" * 64
        else:
            changed["protocol"][field] = "b" * 64
        assert pretraining_sha256(changed) != pretraining_sha256(original)


def test_declared_label_budget_cannot_be_replaced_with_manual_rooms(assets):
    original = create_protocol(assets.source, assets.index, label_percent=25)
    replacements = [original["train_pool"], original["test"], original["labeled_train"][:-1]]
    wrong = list(original["labeled_train"])
    wrong[0] = next(room for room in original["train_pool"] if room not in wrong)
    replacements.append(wrong)
    for rooms in replacements:
        manifest = copy.deepcopy(original)
        manifest["labeled_train"] = rooms
        with pytest.raises(ValueError):
            validate_split(manifest)
    original.pop("labeled_train")
    with pytest.raises(ValueError, match="labeled_train"):
        validate_split(original)


def test_alias_permission_cannot_be_forged_or_applied_to_partial_areas(manifests):
    original = manifests[5]
    mutations = [
        lambda m: m.pop("protocol"),
        lambda m: m["protocol"].update(name="custom"),
        lambda m: m["protocol"].update(test_area=True),
        lambda m: m["protocol"].update(version=1),
        lambda m: m["protocol"].update(label_budget=dict(percent=25, seed=-1)),
        lambda m: m["protocol"].pop("teacher_policy"),
        lambda m: m["protocol"].update(inventory_sha256="0" * 64),
        lambda m: m["train_pool"].pop(),
        lambda m: m["val"].pop(),
        lambda m: m["test"].__setitem__(0, "Area_5/invented_room"),
        lambda m: m["distill_train"].append(m["test"][0]),
        lambda m: m["distill_exclusions"].clear(),
    ]
    for mutate in mutations:
        manifest = copy.deepcopy(original)
        mutate(manifest)
        with pytest.raises(ValueError):
            validate_split(manifest)
    with pytest.raises(ValueError):
        validate_room_inventory(list(S3DIS_ROOMS[:-1]) + [S3DIS_ROOMS[0]])


def test_create_reuses_identical_output_and_preserves_conflicting_output(assets, tmp_path):
    output = tmp_path / "split.json"
    first = create_protocol(assets.source, assets.index, output=output)
    before = (output.read_bytes(), output.stat().st_mtime_ns)
    assert create_protocol(assets.source, assets.index, output=output) == first
    assert (output.read_bytes(), output.stat().st_mtime_ns) == before
    with pytest.raises(FileExistsError):
        create_protocol(assets.source, assets.index, test_area=4, output=output)
    assert (output.read_bytes(), output.stat().st_mtime_ns) == before
    assert load_split(output)["test"] == first["test"]


def test_create_rejects_missing_duplicate_unknown_and_mismatched_teacher_records(assets, tmp_path):
    mutations = [
        lambda rows: rows.pop(),
        lambda rows: rows.append(copy.deepcopy(rows[0])),
        lambda rows: rows[0].update(status="BUILDING"),
        lambda rows: rows[0].update(source_metadata_sha256="0" * 64),
        lambda rows: rows[0].update(verification_sha256="0" * 64),
        lambda rows: rows[0].update(num_points=rows[0]["num_points"] - 1),
        lambda rows: next(row for row in rows if row["status"] == "NO_REGISTERED_VIEWS").pop("reason"),
    ]
    for number, mutate in enumerate(mutations):
        rows = copy.deepcopy(assets.rows)
        mutate(rows)
        index = tmp_path / f"index-{number}.json"
        output = tmp_path / f"split-{number}.json"
        _json(index, dict(schema_version=1, complete=True, rooms=rows))
        with pytest.raises(ValueError):
            create_protocol(assets.source, index, output=output)
        assert not output.exists()


def test_create_rejects_missing_actual_source_array(assets, tmp_path):
    source = tmp_path / "copied-source"
    shutil.copytree(assets.source, source)
    (source / S3DIS_ROOMS[0] / "rgb.npy").unlink()
    with pytest.raises(FileNotFoundError, match="rgb.npy"):
        create_protocol(source, assets.index, output=tmp_path / "rejected.json")
    assert not (tmp_path / "rejected.json").exists()


def _changed_teacher(assets, tmp_path, room, mutate):
    rows = copy.deepcopy(assets.rows)
    row = next(row for row in rows if row["room_id"] == room)
    target = tmp_path / "teacher"
    shutil.copytree(row["root"], target)
    metadata = json.loads((target / "metadata.json").read_text())
    mutate(metadata)
    _json(target / "metadata.json", metadata)
    verification = json.loads((target / "verification.json").read_text())
    verification["metadata_sha256"] = sha256(target / "metadata.json")
    _json(target / "verification.json", verification)
    row.update(root=str(target), metadata_sha256=sha256(target / "metadata.json"),
               verification_sha256=sha256(target / "verification.json"))
    index = tmp_path / "index.json"
    _json(index, dict(schema_version=1, complete=True, rooms=rows))
    return index


def test_teacher_policy_uses_evidence_and_ignores_execution_locations():
    metadata = dict(feature_dim=384, **_teacher_evidence())
    expected = teacher_policy(metadata)
    metadata["config"].update(room_cache="/other/source", torch_hub="/other/hub", device="cpu", chunk_points=8)
    metadata["teacher"].update(checkpoint="/other/weights", torch_version="different")
    assert teacher_policy(metadata) == expected
    mutations = [
        lambda m: m["config"].pop("depth_scale"),
        lambda m: m["teacher"].pop("checkpoint_sha256"),
        lambda m: m["teacher"].update(requires_grad=True),
        lambda m: m["teacher"].update(eval_mode=False),
        lambda m: m["teacher"].update(model="another_model"),
        lambda m: m["teacher"].update(input_size=[504, 504]),
        lambda m: m["teacher"].update(normalization={}),
        lambda m: m.update(feature_dim=1),
    ]
    for mutate in mutations:
        changed = copy.deepcopy(metadata)
        mutate(changed)
        with pytest.raises(ValueError):
            teacher_policy(changed)


@pytest.mark.parametrize("mutate", [
    lambda m: (m["config"].update(image_size=504), m["teacher"].update(input_size=[504, 504])),
    lambda m: m["config"].update(depth_tolerance_m=.3),
    lambda m: m["teacher"].update(checkpoint_sha256="b" * 64),
    lambda m: m["teacher"]["normalization"].update(mean=[0., 0., 0.]),
    lambda m: m["teacher"].update(pixel_to_feature="nearest feature sampling"),
])
def test_selected_teacher_policy_mismatch_fails_after_receipt_refresh(assets, tmp_path, mutate):
    index = _changed_teacher(assets, tmp_path, "Area_1/office_1", mutate)
    with pytest.raises(ValueError, match="different teacher policies"):
        create_protocol(assets.source, index)


def test_heldout_teacher_policy_difference_is_not_training_policy(assets, manifests, tmp_path):
    index = _changed_teacher(assets, tmp_path, "Area_5/office_2",
                             lambda m: m["teacher"].update(checkpoint_sha256="b" * 64))
    changed = create_protocol(assets.source, index)
    assert changed["protocol"]["teacher_policy"] == manifests[5]["protocol"]["teacher_policy"]
    assert changed["protocol"]["teacher_inventory_sha256"] != manifests[5]["protocol"]["teacher_inventory_sha256"]
    with pytest.raises(ValueError, match="different teacher policies"):
        create_protocol(assets.source, index, test_area=4)


def test_create_requires_all_source_rooms_and_cli_works_from_external_cwd(assets, tmp_path):
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    with pytest.raises(ValueError, match="inventory"):
        create_protocol(incomplete, assets.index, output=tmp_path / "missing.json")
    output = tmp_path / "CLI output.json"
    result = subprocess.run([sys.executable, "-m", "ditr_dgcnn.protocol", "create",
                             "--source-root", str(assets.source), "--teacher-index", str(assets.index),
                             "--label-percent", "25", "--subset-seed", "17",
                             "--output", str(output)], cwd=tmp_path, text=True, capture_output=True)
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["train_rooms"] == 204
    assert json.loads(result.stdout)["labeled_rooms"] == 51
    assert json.loads(output.read_text())["protocol"]["label_budget"] == dict(percent=25, seed=17)
    assert len(load_split(output)["val"]) == 68


def _reports(tmp_path, manifests):
    paths = []
    for area, manifest in manifests.items():
        sources = {room: copy.deepcopy(manifest["source_rooms"][room]) for room in manifest["test"]}
        points = sum(row["num_points"] for row in sources.values())
        matrix = [[0] * 13 for _ in range(13)]
        matrix[0][0 if area == 1 else 1] = points
        digest = object_sha256(manifest)
        policy = evaluation_policy(0, 2048)
        report = dict(
            schema_version=1, status="PASS", scope="full rooms", metric_scale="fraction 0..1",
            protocol=copy.deepcopy(manifest["protocol"]), class_names=CLASS_NAMES,
            evaluation_context=dict(method="scratch", training_config_sha256="1" * 64,
                                    training_split_sha256=digest, checkpoint_sha256="2" * 64,
                                    evaluation_policy=policy, evaluation_config_sha256=object_sha256(policy)),
            split_sha256=digest, evaluation_split="test", source_rooms=sources,
            rooms=[dict(room_id=room, points=row["num_points"], evaluated_points=row["num_points"], coverage=1.0)
                   for room, row in sources.items()],
            evaluated_points=points, confusion_matrix=matrix,
        )
        path = tmp_path / f"Area_{area}.json"
        _json(path, report)
        paths.append(path)
    return paths


def test_aggregation_pools_counts_and_reports_mean_fold_separately(manifests, tmp_path):
    paths = _reports(tmp_path, manifests)
    output = tmp_path / "six-fold.json"
    result = aggregate_metrics(paths[::-1], output=output)
    total = sum(row["num_points"] for row in manifests[1]["source_rooms"].values())
    correct = sum(manifests[1]["source_rooms"][room]["num_points"] for room in manifests[1]["test"])
    assert result["evaluated_points"] == total
    assert result["pooled_metrics"]["overall_accuracy"] == pytest.approx(correct / total)
    assert result["mean_fold_metrics"]["overall_accuracy"] == pytest.approx(1 / 6)
    assert result["pooled_metrics"]["overall_accuracy"] != result["mean_fold_metrics"]["overall_accuracy"]
    assert [fold["test_area"] for fold in result["folds"]] == list(range(1, 7))
    before = output.read_bytes(), output.stat().st_mtime_ns
    assert aggregate_metrics(paths, output=output) == result
    assert (output.read_bytes(), output.stat().st_mtime_ns) == before


def test_scoped_teacher_inventory_does_not_weaken_sixfold_identity(assets, manifests, tmp_path):
    index = tmp_path / "scoped-index.json"
    _json(index, scoped_index(assets, [1, 2, 3, 4, 6]))
    mixed = dict(manifests)
    mixed[5] = create_protocol(assets.source, index)
    with pytest.raises(ValueError, match="identity differs"):
        aggregate_metrics(_reports(tmp_path, mixed))


def test_aggregation_allows_different_local_paths_and_metadata_receipts(manifests, tmp_path):
    paths = _reports(tmp_path, manifests)
    expected = aggregate_metrics(paths)["pooled_metrics"]
    for area, path in enumerate(paths, 1):
        report = json.loads(path.read_text())
        report["protocol"]["teacher_index_sha256"] = object_sha256(["local-index", area])
        report["split_sha256"] = object_sha256(["local-split", area])
        report["evaluation_context"]["training_split_sha256"] = report["split_sha256"]
        for room, source in report["source_rooms"].items():
            source["metadata_sha256"] = object_sha256(["local-metadata", area, room])
        _json(path, report)
    assert aggregate_metrics(paths)["pooled_metrics"] == expected


@pytest.mark.parametrize("mutation", [
    lambda r: r["protocol"].update(test_area=1),
    lambda r: r["rooms"].pop(),
    lambda r: r["rooms"].append(copy.deepcopy(r["rooms"][0])),
    lambda r: r["rooms"][0].update(evaluated_points=0),
    lambda r: r["rooms"][0].update(coverage=.5),
    lambda r: r["confusion_matrix"][0].__setitem__(1, 0),
    lambda r: r["confusion_matrix"][0].__setitem__(0, 1.0),
    lambda r: r["evaluation_context"].update(method="finetune"),
    lambda r: r["evaluation_context"].update(training_config_sha256="3" * 64),
    lambda r: r["evaluation_context"].update(evaluation_config_sha256="3" * 64),
    lambda r: r["protocol"].update(label_budget=dict(percent=25, seed=0)),
    lambda r: r["protocol"].update(label_budget=dict(percent=100, seed=1)),
    lambda r: r["protocol"].update(teacher_inventory_sha256="3" * 64),
    lambda r: r["class_names"].reverse(),
    lambda r: r["source_rooms"][r["rooms"][0]["room_id"]]["cache_sha256"].update({"rgb.npy": "0" * 64}),
])
def test_aggregation_rejects_wrong_folds_incomplete_points_or_mixed_identity(manifests, tmp_path, mutation):
    paths = _reports(tmp_path, manifests)
    report = json.loads(paths[1].read_text())
    mutation(report)
    _json(paths[1], report)
    output = tmp_path / "rejected.json"
    with pytest.raises(ValueError):
        aggregate_metrics(paths, output=output)
    assert not output.exists()


@pytest.mark.parametrize("policy", [evaluation_policy(1, 2048), evaluation_policy(0, 1024),
                                    evaluation_policy(0, 2048, 2.0)])
def test_aggregation_rejects_different_valid_evaluation_policies(manifests, tmp_path, policy):
    paths = _reports(tmp_path, manifests)
    report = json.loads(paths[1].read_text())
    report["evaluation_context"].update(evaluation_policy=policy, evaluation_config_sha256=object_sha256(policy))
    validate_evaluation_context(report["evaluation_context"])
    _json(paths[1], report)
    with pytest.raises(ValueError, match="evaluation config identity"):
        aggregate_metrics(paths)


def test_evaluation_policy_requires_exact_full_point_semantics():
    policy = evaluation_policy(0, 2048)
    context = dict(method="scratch", training_config_sha256="1" * 64,
                   training_split_sha256="2" * 64, checkpoint_sha256="3" * 64,
                   evaluation_policy=policy, evaluation_config_sha256=object_sha256(policy))
    assert validate_evaluation_context(context) == context
    for field, value in (("seed", True), ("max_points", 0), ("block_size", float("nan")),
                         ("selection", "subsample"), ("fragmentation", "unshuffled"), ("extra", 1)):
        changed = copy.deepcopy(context)
        changed["evaluation_policy"][field] = value
        changed["evaluation_config_sha256"] = object_sha256(changed["evaluation_policy"])
        with pytest.raises(ValueError):
            validate_evaluation_context(changed)


def test_aggregation_requires_exactly_six_distinct_inputs(manifests, tmp_path):
    paths = _reports(tmp_path, manifests)
    for selected in (paths[:-1], paths + paths[:1], paths[:-1] + paths[:1]):
        with pytest.raises(ValueError):
            aggregate_metrics(selected)
    _json(paths[1], json.loads(paths[0].read_text()))
    with pytest.raises(ValueError, match="Duplicate held-out fold"):
        aggregate_metrics(paths)


@pytest.fixture
def evaluation(assets, manifests, tmp_path):
    manifest = copy.deepcopy(manifests[5])
    split_path = tmp_path / "split.json"
    _json(split_path, manifest)
    checkpoint = tmp_path / "checkpoint.pth"
    checkpoint.write_bytes(b"synthetic checkpoint identity")
    result = tmp_path / "evaluation"
    (result / "result").mkdir(parents=True)

    class Dataset:
        room_ids = manifest["test"]
        room_cache_root = assets.source
        split = "test"
        drop_point = False
        seed = 0
        max_points = 2048
        block_size = 1.5
        smoke_max_points = None

        def get_data_name(self, index):
            return self.room_ids[index].replace("/", "__")

        def __getitem__(self, index):
            labels = np.load(assets.source / self.room_ids[index] / "labels.npy")
            indices = np.arange(len(labels) - int(self.drop_point))[::-1].copy()
            return dict(segment=labels, fragment_list=[dict(index=indices)])

    dataset = Dataset()
    dataset.split_path = split_path
    for index, room in enumerate(dataset.room_ids):
        labels = np.load(assets.source / room / "labels.npy")
        np.save(result / "result" / f"{dataset.get_data_name(index)}_pred.npy", labels)
    policy = evaluation_policy(dataset.seed, dataset.max_points, dataset.block_size)
    context = dict(method="scratch", training_config_sha256="1" * 64,
                   training_split_sha256=sha256(split_path), checkpoint_sha256=sha256(checkpoint),
                   evaluation_policy=policy, evaluation_config_sha256=object_sha256(policy))
    cfg = SimpleNamespace(save_path=str(result), weight=str(checkpoint), evaluation_context=context,
                          seed=0, data=SimpleNamespace(names=CLASS_NAMES, num_classes=13))
    return cfg, dataset, manifest


def test_protocol_metrics_seal_verified_context_and_every_expected_point(evaluation):
    cfg, dataset, manifest = evaluation
    result = summarize_predictions(cfg, dataset)
    assert result["protocol"] == manifest["protocol"]
    assert result["evaluation_context"] == cfg.evaluation_context
    assert result["class_names"] == CLASS_NAMES
    assert set(result["source_rooms"]) == set(manifest["test"])
    assert result["evaluated_points"] == sum(row["num_points"] for row in result["source_rooms"].values())
    assert result["overall_accuracy"] == 1


@pytest.mark.parametrize("field,value", [
    ("method", "fine"), ("checkpoint_sha256", "0" * 64), ("training_split_sha256", "0" * 64),
])
def test_protocol_metrics_reject_unverified_context(evaluation, field, value):
    cfg, dataset, _ = evaluation
    cfg.evaluation_context[field] = value
    with pytest.raises(ValueError):
        summarize_predictions(cfg, dataset)
    assert not (Path(cfg.save_path) / "metrics.json").exists()


@pytest.mark.parametrize("field,value", [("seed", 1), ("max_points", 1024), ("block_size", 2.0),
                                        ("smoke_max_points", 1)])
def test_protocol_metrics_reject_actual_evaluation_policy_mismatch(evaluation, field, value):
    cfg, dataset, _ = evaluation
    setattr(dataset, field, value)
    with pytest.raises(ValueError):
        summarize_predictions(cfg, dataset)
    assert not (Path(cfg.save_path) / "metrics.json").exists()


def test_protocol_metrics_require_context_and_complete_fragment_coverage(evaluation):
    cfg, dataset, _ = evaluation
    context = cfg.evaluation_context
    cfg.evaluation_context = None
    with pytest.raises(ValueError, match="context"):
        summarize_predictions(cfg, dataset)
    cfg.evaluation_context = context
    dataset.drop_point = True
    with pytest.raises(ValueError, match="every original point"):
        summarize_predictions(cfg, dataset)
    assert not (Path(cfg.save_path) / "metrics.json").exists()


def test_protocol_metrics_reject_incorrect_sealed_point_count(evaluation):
    cfg, dataset, manifest = evaluation
    manifest["source_rooms"][dataset.room_ids[0]]["num_points"] -= 1
    manifest["protocol"]["source_inventory_sha256"] = source_inventory_sha256(manifest["source_rooms"])
    _json(dataset.split_path, manifest)
    cfg.evaluation_context["training_split_sha256"] = sha256(dataset.split_path)
    with pytest.raises(ValueError, match="point count"):
        summarize_predictions(cfg, dataset)
    assert not (Path(cfg.save_path) / "metrics.json").exists()


def _block_dataset(source, split_path, rooms, **options):
    from ditr_dgcnn.data import CachedS3DISBlocks
    return CachedS3DISBlocks(room_cache_root=str(source), split_path=str(split_path),
                            rooms=rooms, npoints=2, samples_per_epoch=1, **options)


def test_direct_loader_accepts_scoped_holdout_but_never_skips_requested_uncached_room(assets, tmp_path):
    index = tmp_path / "index.json"
    _json(index, scoped_index(assets, [1, 2, 3, 4, 6]))
    manifest = create_protocol(assets.source, index)
    split = tmp_path / "split.json"
    _json(split, manifest)
    dataset = _block_dataset(assets.source, split, manifest["distill_train"], phase="distill", teacher_index=str(index))
    assert dataset.room_ids == manifest["distill_train"]
    assert not dataset.excluded_rooms
    room = "Area_5/office_2"
    _json(split, dict(train_pool=[room], val=["Area_1/office_1"], test=[], class_names=CLASS_NAMES))
    with pytest.raises(ValueError, match="missing or unverified teacher targets"):
        _block_dataset(assets.source, split, [room], phase="distill", teacher_index=str(index),
                       allow_missing_teacher_rooms=True)


def test_direct_loader_cannot_bypass_full_protocol_label_budget(assets, tmp_path):
    manifest = create_protocol(assets.source, assets.index, label_percent=25)
    split = tmp_path / "split.json"
    _json(split, manifest)
    selected = manifest["labeled_train"]
    omitted = next(room for room in manifest["train_pool"] if room not in manifest["labeled_train"])
    assert _block_dataset(assets.source, split, selected, phase="finetune").room_ids == selected
    with pytest.raises(ValueError, match="outside the train split"):
        _block_dataset(assets.source, split, [omitted], phase="finetune")
    dataset = _block_dataset(assets.source, split, manifest["distill_train"], phase="distill",
                             teacher_index=str(assets.index))
    assert omitted in dataset.room_ids


@pytest.mark.parametrize("mode,group", [("finetune", "labeled_train"), ("distill", "distill_train"),
                                         ("val", "val"), ("fragments-val", "val"), ("fragments-test", "test")])
@pytest.mark.parametrize("label_percent", [25, 100])
def test_full_protocol_requires_every_declared_room_but_custom_splits_allow_subsets(assets, manifests, tmp_path,
                                                                                   mode, group, label_percent):
    from ditr_dgcnn.data import S3DISRoomFragments, _checked_rooms

    manifest = copy.deepcopy(manifests[5])
    manifest["protocol"]["label_budget"]["percent"] = label_percent
    manifest["labeled_train"] = select_labeled_rooms(manifest["train_pool"], label_percent)
    split = tmp_path / "split.json"
    _json(split, manifest)

    def dataset(rooms):
        if mode.startswith("fragments-"):
            return S3DISRoomFragments(room_cache_root=str(assets.source), split_path=str(split),
                                      rooms=rooms, split=group)
        return _block_dataset(assets.source, split, rooms, phase=mode, teacher_index=str(assets.index))

    complete = manifest[group]
    assert dataset(complete[::-1]).room_ids == complete[::-1]
    with pytest.raises(ValueError, match="complete declared split"):
        dataset(complete[:1])
    # The helper's file-loading path must preserve the same protocol marker.
    checked_split = {"finetune": "train", "distill": "distill", "val": "val"}.get(mode, group)
    with pytest.raises(ValueError, match="complete declared split"):
        _checked_rooms(complete[:1], split, checked_split)

    custom = {key: manifest[key] for key in ("train_pool", "labeled_train", "distill_train", "val", "test")}
    midpoint = len(manifest["val"]) // 2
    custom["val"], custom["test"] = manifest["val"][:midpoint], manifest["test"][midpoint:]
    _json(split, custom)
    assert dataset(custom[group][:1]).room_ids == custom[group][:1]


def test_direct_loader_rejects_changed_teacher_policy_even_with_new_index_receipt(assets, manifests, tmp_path):
    room = "Area_1/office_1"
    index = _changed_teacher(assets, tmp_path, room,
                             lambda m: m["teacher"].update(checkpoint_sha256="b" * 64))
    manifest = copy.deepcopy(manifests[5])
    manifest["protocol"]["teacher_index_sha256"] = sha256(index)
    split = tmp_path / "split.json"
    _json(split, manifest)
    with pytest.raises(ValueError, match="Teacher policy differs from the sealed protocol"):
        _block_dataset(assets.source, split, manifest["distill_train"], phase="distill", teacher_index=str(index))


def test_protocol_dataset_rejects_different_self_consistent_source_before_sampling(assets, manifests, tmp_path):
    manifest = manifests[5]
    room = manifest["train_pool"][0]
    source = tmp_path / "different source"
    directory = source / room
    shutil.copytree(assets.source / room, directory)
    colors = np.load(directory / "rgb.npy")
    colors[0, 0] = 1
    np.save(directory / "rgb.npy", colors)
    metadata = json.loads((directory / "metadata.json").read_text())
    metadata["cache_sha256"]["rgb.npy"] = sha256(directory / "rgb.npy")
    _json(directory / "metadata.json", metadata)
    legacy = tmp_path / "legacy.json"
    _json(legacy, dict(train_pool=[room], val=manifest["val"][:1], test=[]))
    # This cache passes the original self-consistency checks.
    assert _block_dataset(source, legacy, [room], phase="finetune")._get_room(room).rgb[0, 0] == 1
    split = tmp_path / "sealed.json"
    _json(split, manifest)
    dataset = _block_dataset(source, split, manifest["labeled_train"], phase="finetune")
    with patch("ditr_dgcnn.data.make_sample") as sampler:
        with pytest.raises(ValueError, match="Source room differs from the sealed protocol"):
            dataset[0]
        sampler.assert_not_called()


def test_protocol_dataset_binds_teacher_index_even_when_replacement_is_valid(assets, manifests, tmp_path):
    manifest = manifests[5]
    room = manifest["distill_train"][0]
    rows = copy.deepcopy(assets.rows)
    row = next(row for row in rows if row["room_id"] == room)
    teacher = tmp_path / "different teacher"
    shutil.copytree(row["root"], teacher)
    features = np.load(teacher / "teacher_features.npy")
    features[:, 0], features[:, 1] = 0, 1
    np.save(teacher / "teacher_features.npy", features)
    metadata = json.loads((teacher / "metadata.json").read_text())
    metadata["artifact_sha256"]["teacher_features.npy"] = sha256(teacher / "teacher_features.npy")
    _json(teacher / "metadata.json", metadata)
    verification = json.loads((teacher / "verification.json").read_text())
    verification["metadata_sha256"] = sha256(teacher / "metadata.json")
    _json(teacher / "verification.json", verification)
    row.update(root=str(teacher), metadata_sha256=sha256(teacher / "metadata.json"),
               verification_sha256=sha256(teacher / "verification.json"))
    replacement = tmp_path / "different index.json"
    _json(replacement, dict(schema_version=1, complete=True, rooms=rows))
    # The replacement index/cache is independently valid, but belongs to a new seal.
    updated = create_protocol(assets.source, replacement)
    assert updated["protocol"]["teacher_inventory_sha256"] != manifest["protocol"]["teacher_inventory_sha256"]
    assert pretraining_sha256(updated) != pretraining_sha256(manifest)
    legacy = tmp_path / "legacy.json"
    _json(legacy, dict(train_pool=[room], val=manifest["val"][:1], test=[]))
    legacy_dataset = _block_dataset(assets.source, legacy, [room], phase="distill", teacher_index=str(replacement))
    legacy_dataset._get_room(room)
    assert np.all(legacy_dataset._teachers[room].teacher_features[:, 1] == 1)
    split = tmp_path / "sealed.json"
    _json(split, manifest)
    with patch("ditr_dgcnn.data.make_sample") as sampler:
        with pytest.raises(ValueError, match="Teacher index differs from the sealed protocol"):
            _block_dataset(assets.source, split, manifest["distill_train"], phase="distill", teacher_index=str(replacement))
        sampler.assert_not_called()
    with pytest.raises(ValueError, match="without overrides"):
        _block_dataset(assets.source, split, manifest["distill_train"], phase="distill",
                       teacher_index=str(assets.index), teacher_roots={room: str(teacher)})


def test_protocol_dataset_accepts_original_source_and_index_and_checks_index_before_load(assets, manifests, tmp_path):
    manifest = manifests[5]
    room = manifest["distill_train"][0]
    split, index = tmp_path / "split.json", tmp_path / "index.json"
    _json(split, manifest)
    index.write_bytes(assets.index.read_bytes())
    valid = _block_dataset(assets.source, split, manifest["distill_train"], phase="distill", teacher_index=str(index))
    assert len(valid._get_room(room)) == manifest["source_rooms"][room]["num_points"]
    changed = _block_dataset(assets.source, split, manifest["distill_train"], phase="distill", teacher_index=str(index))
    index.write_text(index.read_text() + "\n")
    with patch("ditr_dgcnn.data.make_sample") as sampler:
        with pytest.raises(ValueError, match="Teacher index differs from the sealed protocol"):
            changed[0]
        sampler.assert_not_called()
