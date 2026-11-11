"""Full preset with real protocol generation and inert training executables."""
import json
import shutil
from pathlib import Path
import pytest

from test_cached_ditr_protocol import assets, scoped_index
from test_cached_pipeline_launcher import Harness, ROOT, options, snapshot


@pytest.fixture
def h(tmp_path, assets):
    h = Harness(tmp_path)
    h.index = h.root / "full teacher/index.json"
    h.index.parent.mkdir()
    h.index.write_bytes(assets.index.read_bytes())
    h.settings.update(PROTOCOL="area-holdout", TEST_AREA="5", PREP_ROOT=str(ROOT),
                      S3DIS_SPLIT=str(h.root / "full split.json"),
                      S3DIS_CACHE_ROOT=str(assets.source), ALIGNED_INDEX=str(h.index))
    h.settings.pop("SAMPLES_PER_EPOCH")
    h.settings.pop("VAL_SAMPLES")
    code = h.stub.read_text().replace("eval_run=os.environ.get('EVAL_RUN'), **values)",
        "eval_run=os.environ.get('EVAL_RUN'), eval_context=os.environ.get('EVALUATION_CONTEXT'), **values)")
    h.stub.write_text(code)
    h.python.write_text(code)
    return h


def test_full_dryrun_stdlib_external_cwd_spaces_and_future_inputs(h):
    h.env["STUB_STDLIB_ONLY"] = "1"
    future = h.root / "future database"
    h.write_config(DB_ROOT=str(future), S3DIS_CACHE_ROOT=str(future / "arrays"),
                   ALIGNED_INDEX=str(future / "teacher/index.json"))
    before = snapshot(h.root)
    result = h.run("all", "--dry-run")
    assert result.returncode == 0, result.stderr + result.stdout
    assert snapshot(h.root) == before and not h.rows()
    stages = [line for line in result.stdout.splitlines() if line.startswith("[")]
    assert stages == ["[setup]", "[prepare]", "[cache]", "[split]", "[distill]", "[finetune]", "[scratch]",
                      "[evaluate-finetune]", "[evaluate-scratch]"]
    assert "prepare-all" in result.stdout and "cache-all" in result.stdout
    assert "ditr_dgcnn.protocol create" in result.stdout
    assert "aligned-data-generation" not in result.stdout
    assert "--areas 1 2 3 4 6" in result.stdout
    assert "--geometry-device cuda:0 --teacher-batch-size 4 --aggregation-device auto" in result.stdout


@pytest.mark.parametrize("area", range(1, 7))
@pytest.mark.parametrize("scope", ["train", "all"])
def test_default_cache_path_and_area_flags_are_fold_scoped(h, area, scope):
    h.settings.pop("ALIGNED_INDEX")
    future = h.root / "future database"
    result = h.run("all", "--dry-run", DB_ROOT=str(future), TEST_AREA=str(area), CACHE_AREAS=scope,
                   S3DIS_CACHE_ROOT=str(future / "arrays"), TEACHER_BATCH_SIZE="2", AGGREGATION_DEVICE="cpu")
    assert result.returncode == 0, result.stderr + result.stdout
    name = "full" if scope == "all" else f"train-excluding-area{area}"
    assert str(future / f"pix2point/teacher/{name}/index.json") in result.stdout
    areas = [other for other in range(1, 7) if scope == "all" or other != area]
    assert "--areas " + " ".join(map(str, areas)) in result.stdout
    assert "--teacher-batch-size 2 --aggregation-device cpu" in result.stdout
    assert not h.rows()


def test_scoped_cache_runs_quarter_labels_with_complete_evaluation(h, assets):
    h.index.write_text(json.dumps(scoped_index(assets, [1, 2, 3, 4, 6])))
    result = h.run("all", LABEL_PERCENT="25")
    assert result.returncode == 0, result.stderr + result.stdout
    manifest = json.loads(Path(h.settings["S3DIS_SPLIT"]).read_text())
    assert len(manifest["train_pool"]) == 204 and len(manifest["labeled_train"]) == 51
    assert len(manifest["test"]) == 68 and manifest["test"] == manifest["val"]
    assert len(manifest["distill_train"]) == 203
    assert all(row["eval_split"] == "test" for row in h.rows("runtime") if row["stage"] == "evaluate")


def test_unrequested_training_rooms_fail_before_launcher_filters_verified_rows(h, assets):
    h.index.write_text(json.dumps(scoped_index(assets, [1, 2, 3, 4])))
    result = h.run("all", LABEL_PERCENT="25")
    assert result.returncode != 0 and "Training room was NOT_REQUESTED" in result.stderr
    assert not h.rows() and not h.run_root.exists()


def test_all_cache_scope_rejects_a_scoped_index_without_mutation(h, assets):
    h.index.write_text(json.dumps(scoped_index(assets, [1, 2, 3, 4, 6])))
    before = h.index.read_bytes()
    result = h.run("cache", CACHE_AREAS="all")
    assert result.returncode != 0 and "all-Area index" in result.stderr
    assert h.index.read_bytes() == before and not h.rows()


def test_full_existing_assets_all_flow_and_area5_budget(h):
    result = h.run("all")
    assert result.returncode == 0, result.stderr + result.stdout
    manifest = json.loads(Path(h.settings["S3DIS_SPLIT"]).read_text())
    assert len(manifest["train_pool"]) == 204 and len(manifest["test"]) == 68
    assert manifest["val"] == manifest["test"] and len(manifest["distill_train"]) == 203
    rows = h.rows("runtime")
    assert [row["stage"] for row in rows] == ["distill", "finetune", "scratch", "evaluate", "evaluate"]
    assert options(rows[1]) == options(rows[2])
    assert options(rows[1])["data.train.samples_per_epoch"] == "13056"
    assert options(rows[1])["data.val.samples_per_epoch"] == "1360"
    contexts = [json.loads(row["eval_context"]) for row in rows[3:]]
    assert [context["method"] for context in contexts] == ["finetune", "scratch"]
    assert all(row["eval_split"] == "test" and row["eval_run"].endswith("-test") for row in rows[3:])
    assert all(row.get("eval_context") is None for row in rows[:3])
    assert not h.rows("prep") and not h.rows("clone")


def test_full_split_stage_needs_no_gpu_or_training_interpreter(h):
    h.env["STUB_GPU"] = ""
    result = h.run("split", TRAIN_PYTHON=str(h.root / "missing train python"),
                   PREP_PYTHON=str(h.root / "missing prep python"))
    assert result.returncode == 0, result.stderr + result.stdout
    assert Path(h.settings["S3DIS_SPLIT"]).is_file()
    assert not h.run_root.exists() and not h.rows("runtime") and not h.rows("prep")


@pytest.mark.parametrize("changes", [{"TEST_AREA": "0"}, {"TEST_AREA": "7"},
                                     {"TEST_AREA": "5,6"}, {"PROTOCOL": "unknown"},
                                     {"CACHE_AREAS": "1,2"}, {"TEACHER_BATCH_SIZE": "0"},
                                     {"TEACHER_BATCH_SIZE": "wrong"}, {"AGGREGATION_DEVICE": "cuda:-1"}])
def test_full_invalid_settings_fail_before_commands(h, changes):
    result = h.run("all", **changes)
    assert result.returncode != 0
    assert not h.rows() and not h.run_root.exists() and not h.work.exists()


def test_full_missing_raw_inputs_fail_before_setup_or_outputs(h):
    future = h.root / "future dataset"
    result = h.run("all", S3DIS_CACHE_ROOT=str(future / "arrays"), ALIGNED_INDEX=str(future / "teacher/index.json"))
    assert result.returncode != 0
    assert not h.rows() and not future.exists() and not h.work.exists() and not h.run_root.exists()


def test_cache_only_requires_prepared_sources_before_teacher_setup(h):
    future = h.root / "future dataset"
    result = h.run("cache", S3DIS_CACHE_ROOT=str(future / "arrays"), ALIGNED_INDEX=str(future / "teacher/index.json"))
    assert result.returncode != 0 and "run prepare first" in result.stderr
    assert not h.rows() and not future.exists()


def test_incomplete_teacher_inventory_is_not_silently_filtered(h):
    index = json.loads(h.index.read_text())
    index["rooms"].pop()
    h.index.write_text(json.dumps(index))
    result = h.run("all")
    assert result.returncode != 0 and not h.rows() and not h.run_root.exists()


def test_full_output_paths_cannot_modify_raw_inputs(h):
    raw = h.root / "raw inputs"
    result = h.run("prepare", S3DIS_RAW_ROOT=str(raw), S3DIS_CACHE_ROOT=str(raw / "arrays"))
    assert result.returncode != 0 and "must not overlap" in result.stderr
    assert not raw.exists() and not h.rows()


def test_eval_rejects_wrong_checkpoint_receipt_before_outputs(h):
    result = h.run("all")
    assert result.returncode == 0, result.stderr
    old = h.run_root
    receipt = old / "finetune/pipeline-settings.json"
    value = json.loads(receipt.read_text()); value["stage"] = "scratch"
    receipt.write_text(json.dumps(value))
    h.log.unlink()
    new = h.root / "new evaluation"
    result = h.run("evaluate", RUN_ROOT=str(new), FINETUNE_CHECKPOINT=str(old / "finetune/model/model_best.pth"),
                   SCRATCH_CHECKPOINT=str(old / "scratch/model/model_best.pth"))
    assert result.returncode != 0 and "method/upstream identity" in result.stderr
    assert not new.exists() and not h.rows("runtime")


def test_per_room_sampling_identity_matches_different_folds(h):
    result = h.run("all")
    assert result.returncode == 0, result.stderr
    first = {json.loads(row["eval_context"])["method"]: json.loads(row["eval_context"])
             for row in h.rows("runtime") if row["stage"] == "evaluate"}
    h.log.unlink()
    result = h.run("all", TEST_AREA="1", S3DIS_SPLIT=str(h.root / "area1.json"), RUN_ROOT=str(h.root / "area1 run"))
    assert result.returncode == 0, result.stderr
    second = {json.loads(row["eval_context"])["method"]: json.loads(row["eval_context"])
              for row in h.rows("runtime") if row["stage"] == "evaluate"}
    for method in first:
        assert first[method]["training_config_sha256"] == second[method]["training_config_sha256"]
        assert first[method]["training_split_sha256"] != second[method]["training_split_sha256"]
    row = next(row for row in h.rows("runtime") if row["stage"] == "finetune")
    assert options(row)["data.train.samples_per_epoch"] == str(228 * 64)


def test_finetune_identity_includes_distillation_budget(h):
    first_run = h.run("all")
    assert first_run.returncode == 0, first_run.stderr
    first = {json.loads(row["eval_context"])["method"]: json.loads(row["eval_context"])
             for row in h.rows("runtime") if row["stage"] == "evaluate"}
    h.log.unlink()
    second_run = h.run("all", DISTILL_EPOCHS="3", RUN_ROOT=str(h.root / "other distill budget"))
    assert second_run.returncode == 0, second_run.stderr
    second = {json.loads(row["eval_context"])["method"]: json.loads(row["eval_context"])
              for row in h.rows("runtime") if row["stage"] == "evaluate"}
    assert first["finetune"]["training_config_sha256"] != second["finetune"]["training_config_sha256"]
    assert first["scratch"]["training_config_sha256"] == second["scratch"]["training_config_sha256"]


@pytest.mark.parametrize("setting,relative", [("WORK_ROOT", "raw/tools"),
                                              ("DITR_ROOT", "registered/ditr"),
                                              ("DB_ROOT", "raw")])
def test_setup_destinations_cannot_write_into_raw_or_registered_inputs(h, setting, relative):
    inputs = h.root / "protected inputs"
    result = h.run("setup", S3DIS_RAW_ROOT=str(inputs / "raw"),
                   REGISTERED_ROOT=str(inputs / "registered"), **{setting: str(inputs / relative)})
    assert result.returncode != 0 and "must not overlap raw data" in result.stderr
    assert not inputs.exists() and not h.rows() and not h.run_root.exists()


def test_standalone_scratch_rejects_valid_but_different_sealed_source(h):
    result = h.run("split")
    assert result.returncode == 0, result.stderr
    source = h.root / "replacement source"
    shutil.copytree(h.settings["S3DIS_CACHE_ROOT"], source)
    metadata = source / "Area_1/office_1/metadata.json"
    value = json.loads(metadata.read_text())
    value["source"]["source_root"] = str(source)
    metadata.write_text(json.dumps(value))
    result = h.run("scratch", S3DIS_CACHE_ROOT=str(source))
    assert result.returncode != 0 and "sealed benchmark manifest" in result.stderr
    assert not h.run_root.exists() and not h.rows("runtime")


def test_standalone_distillation_rejects_changed_sealed_index(h):
    result = h.run("split")
    assert result.returncode == 0, result.stderr
    index = json.loads(h.index.read_text())
    index["comment"] = "A different but still valid index"
    h.index.write_text(json.dumps(index))
    result = h.run("distill")
    assert result.returncode != 0 and "sealed benchmark manifest" in result.stderr
    assert not h.run_root.exists() and not h.rows("runtime")


def test_finetune_resume_retains_lineage_without_original_encoder(h):
    result = h.run("all")
    assert result.returncode == 0, result.stderr
    encoder = h.run_root / "distill/model/encoder_last.pth"
    encoder.unlink()
    h.log.unlink()
    result = h.run("finetune", "--resume")
    assert result.returncode == 0, result.stderr
    assert [row["stage"] for row in h.rows("runtime")] == ["finetune"]
    assert options(h.rows("runtime")[0])["resume"] == "True"


def test_physical_gpu_choice_does_not_change_fold_configuration_identity(h):
    h.env["STUB_GPU"] = "0"
    result = h.run("all", GPU_ID="0")
    assert result.returncode == 0, result.stderr
    first = {json.loads(row["eval_context"])["method"]: json.loads(row["eval_context"])
             for row in h.rows("runtime") if row["stage"] == "evaluate"}
    h.log.unlink()
    h.env["STUB_GPU"] = "2"
    result = h.run("all", GPU_ID="2", RUN_ROOT=str(h.root / "different GPU run"))
    assert result.returncode == 0, result.stderr
    second = {json.loads(row["eval_context"])["method"]: json.loads(row["eval_context"])
              for row in h.rows("runtime") if row["stage"] == "evaluate"}
    assert all(first[method]["training_config_sha256"] == second[method]["training_config_sha256"]
               for method in first)


@pytest.mark.parametrize("percent,labeled", [(25, 51), (100, 204)])
def test_label_budget_changes_only_supervised_sampling(h, percent, labeled):
    result = h.run("all", LABEL_PERCENT=percent, SUBSET_SEED=3)
    assert result.returncode == 0, result.stderr + result.stdout
    manifest = json.loads(Path(h.settings["S3DIS_SPLIT"]).read_text())
    assert len(manifest["labeled_train"]) == labeled
    assert len(manifest["distill_train"]) == 203
    rows = h.rows("runtime")
    assert options(rows[0])["data.train.samples_per_epoch"] == str(204 * 64)
    assert options(rows[1]) == options(rows[2])
    assert options(rows[1])["data.train.samples_per_epoch"] == str(labeled * 64)
    for stage in ("finetune", "scratch"):
        receipt = json.loads((h.run_root / stage / "pipeline-settings.json").read_text())
        assert receipt["label_budget"] == dict(percent=percent, seed=3)


def test_same_encoder_can_finetune_with_both_label_budgets(h):
    result = h.run("all", LABEL_PERCENT=100)
    assert result.returncode == 0, result.stderr
    original = json.loads(Path(h.settings["S3DIS_SPLIT"]).read_text())
    encoder = h.run_root / "distill/model/encoder_last.pth"
    h.log.unlink()
    result = h.run("split", LABEL_PERCENT=25, S3DIS_SPLIT=str(h.root / "25 percent split.json"),
                   RUN_ROOT=str(h.root / "25 percent run"), DISTILLED_ENCODER=str(encoder))
    assert result.returncode == 0, result.stderr
    selected = json.loads(Path(h.settings["S3DIS_SPLIT"]).read_text())
    assert selected["distill_train"] == original["distill_train"]
    assert len(selected["labeled_train"]) == 51
    result = h.run("finetune")
    assert result.returncode == 0, result.stderr
    assert [row["stage"] for row in h.rows("runtime")] == ["finetune"]
    assert options(h.rows("runtime")[0])["data.train.samples_per_epoch"] == "3264"


def test_evaluation_identity_tracks_actual_settings(h):
    result = h.run("all")
    assert result.returncode == 0, result.stderr
    first = [json.loads(row["eval_context"]) for row in h.rows("runtime") if row["stage"] == "evaluate"]
    h.log.unlink()
    result = h.run("evaluate", SEED=9, EVAL_MAX_POINTS=64, RUN_ROOT=str(h.root / "different evaluation"),
                   FINETUNE_CHECKPOINT=str(h.run_root / "finetune/model/model_best.pth"),
                   SCRATCH_CHECKPOINT=str(h.run_root / "scratch/model/model_best.pth"))
    assert result.returncode == 0, result.stderr
    second = [json.loads(row["eval_context"]) for row in h.rows("runtime")]
    for before, after in zip(first, second):
        assert before["training_config_sha256"] == after["training_config_sha256"]
        assert before["evaluation_config_sha256"] != after["evaluation_config_sha256"]
        assert after["evaluation_policy"]["seed"] == 9
        assert after["evaluation_policy"]["max_points"] == 64


@pytest.mark.parametrize("room,accepted", [("Area_1/office_1", False), ("Area_5/office_2", True)])
def test_launcher_checks_teacher_policy_for_training_rooms(h, room, accepted):
    from ditr_dgcnn.protocol import sha256
    index = json.loads(h.index.read_text())
    row = next(row for row in index["rooms"] if row["room_id"] == room)
    target = h.root / "changed teacher"
    shutil.copytree(row["root"], target)
    metadata_path, verification_path = target / "metadata.json", target / "verification.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["config"]["depth_tolerance_m"] = 0.1
    metadata_path.write_text(json.dumps(metadata))
    verification = json.loads(verification_path.read_text())
    verification["metadata_sha256"] = sha256(metadata_path)
    verification_path.write_text(json.dumps(verification))
    row.update(root=str(target), metadata_sha256=sha256(metadata_path),
               verification_sha256=sha256(verification_path))
    h.index.write_text(json.dumps(index))
    result = h.run("all")
    if accepted:
        assert result.returncode == 0, result.stderr
    else:
        assert result.returncode != 0 and "policy" in result.stderr.lower()
        assert not h.rows() and not h.run_root.exists()


@pytest.mark.parametrize("changes", [{"LABEL_PERCENT": 50}, {"LABEL_PERCENT": "25.0"},
                                     {"SUBSET_SEED": -1}])
def test_invalid_label_controls_fail_before_outputs(h, changes):
    result = h.run("all", **changes)
    assert result.returncode != 0
    assert not h.rows() and not h.run_root.exists()
