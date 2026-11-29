"""Execute the launcher against small verified assets and inert tool doubles."""
import hashlib
import json
import os
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
LAUNCHER = ROOT / "scripts/run_cached_pipeline.sh"
DITR_PIN = "f66d1dadb82e97ded7750567a043e4783305b01c"
PREP_PIN = "2bcba889f35553b06411276459e96e8fe4971857"
CLASSES = ["ceiling", "floor", "wall", "beam", "column", "window", "door", "table",
           "chair", "sofa", "bookcase", "board", "clutter"]

STUB = r"""#!/usr/bin/env python3
import json, os, pathlib, shutil, sys
args = sys.argv[1:]
name = pathlib.Path(sys.argv[0]).name

def log(kind, **values):
    row = dict(kind=kind, args=args, executable=sys.argv[0],
               gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),
               pythonpath=os.environ.get('PYTHONPATH'),
               eval_split=os.environ.get('EVAL_SPLIT'), eval_run=os.environ.get('EVAL_RUN'), **values)
    with open(os.environ['STUB_LOG'], 'a') as stream:
        stream.write(json.dumps(row) + '\n')

def fake_env(path):
    path = pathlib.Path(path)
    (path/'bin').mkdir(parents=True, exist_ok=True)
    for executable in ('python', 'uv'):
        target = path/'bin'/executable
        shutil.copy2(os.environ['STUB_SOURCE'], target)
        target.chmod(0o755)
    (path/'pyvenv.cfg').write_text('home = stub\n')

if name == 'git':
    if 'clone' in args:
        target = pathlib.Path(args[-1]); target.mkdir(parents=True)
        (target/'.git').mkdir()
        for file in ('pointcept/engines/train.py', 'scripts/setup_aligned_data.sh',
                     'scripts/generate_area3.sh', 'src/aligned_data/__init__.py', 'pyproject.toml', 'uv.lock'):
            path = target/file; path.parent.mkdir(parents=True, exist_ok=True); path.touch()
        log('clone'); sys.exit(0)
    if 'checkout' in args:
        log('checkout'); sys.exit(0)
    target = args[args.index('-C')+1] if '-C' in args else ''
    if 'rev-parse' in args:
        if '--show-toplevel' in args: print(target)
        else:
            pin = os.environ['STUB_DITR_PIN'] if target == os.environ['STUB_DITR_ROOT'] else os.environ['STUB_PREP_PIN']
            print(pin)
    elif 'status' in args and os.environ.get('STUB_DIRTY') == target:
        print(' M tracked.py')
    sys.exit(0)
if name == 'nvidia-smi':
    print(os.environ.get('STUB_GPU', '2')); sys.exit(0)
if name == 'nvcc':
    print('Cuda compilation tools, release ' + os.environ.get('STUB_CUDA_VERSION', '12.4') + ', V12.4.131')
    sys.exit(0)
if name in ('c++', 'g++', 'gcc', 'make'):
    print('stub compiler'); sys.exit(0)
if name == 'uv':
    if '--version' in args: print('uv 0.9.5'); sys.exit(0)
    log('uv')
    if args and args[0] == 'sync': fake_env(os.environ['UV_PROJECT_ENVIRONMENT'])
    if args and args[0] == 'venv': fake_env(args[-1])
    sys.exit(0)
if name == 'system-python':
    if os.environ.get('STUB_VENV_FAIL') and any('ensurepip' in arg for arg in args):
        print('No module named ensurepip', file=sys.stderr); sys.exit(19)
    if args[:2] == ['-m', 'venv']:
        log('venv'); fake_env(args[-1]); sys.exit(0)
    flags = ['-I', '-S'] if os.environ.get('STUB_STDLIB_ONLY') else []
    os.execv(os.environ['STUB_REAL_PYTHON'], [os.environ['STUB_REAL_PYTHON'], *flags, *args])
# Prepared/new environment Python double. Runtime import checks succeed without CUDA work.
if '-m' not in args:
    if os.environ.get('STUB_RUNTIME_FAIL'):
        print('CUDA runtime unavailable', file=sys.stderr); sys.exit(18)
    sys.exit(0)
module = args[args.index('-m')+1]
if module == 'pip':
    log('pip'); sys.exit(0)
if module == 'aligned_data':
    command = args[args.index('-m')+2]
    log('prep', stage=command)
    if os.environ.get('STUB_FAIL_STAGE') == command: sys.exit(17)
    if command == 'area3':
        db = pathlib.Path(args[args.index('--db-root')+1])
        template = pathlib.Path(os.environ['STUB_CACHE_TEMPLATE'])
        shutil.copytree(template/'arrays', db/'pix2point/room_arrays', dirs_exist_ok=True)
        shutil.copytree(template/'teacher', db/'pix2point/teacher/Area_3', dirs_exist_ok=True)
    sys.exit(0)
if module == 'ditr_dgcnn':
    command = args[args.index('-m')+2]
    config = pathlib.Path(args[args.index('--config-file')+1]).stem
    stage = config if command == 'train' else 'evaluate'
    log('runtime', stage=stage)
    if os.environ.get('STUB_FAIL_STAGE') == stage: sys.exit(17)
    options = dict(item.split('=', 1) for item in args[args.index('--options')+1:]) if '--options' in args else {}
    if command == 'train':
        variable = {'distill':'DISTILL_RUN', 'finetune':'FINETUNE_RUN', 'scratch':'SCRATCH_RUN'}[stage]
        output = pathlib.Path(options.get('save_path', os.environ.get(variable, str(pathlib.Path(os.environ['RUN_ROOT'])/stage))))
        (output/'model').mkdir(parents=True, exist_ok=True)
        (output/'model/model_last.pth').write_bytes(b'full-checkpoint')
        (output/'model/model_best.pth').write_bytes(b'best-checkpoint')
        if stage == 'distill': (output/'model/encoder_last.pth').write_bytes(b'encoder')
        (output/'config.py').write_text('# upstream resolved config stub\n')
    else:
        output = pathlib.Path(options.get('save_path', os.environ['EVAL_RUN']))
        (output/'result').mkdir(parents=True, exist_ok=True)
        (output/'metrics.json').write_text('{"status":"PASS"}\n')
    sys.exit(0)
raise SystemExit('unexpected module: '+module)
"""


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make_assets(root):
    arrays = root / "arrays"
    for room_id in ("Area_3/office_10", "Area_3/hallway_5"):
        room = arrays / room_id
        room.mkdir(parents=True)
        values = {"xyz": np.zeros((8, 3), np.float32), "rgb": np.zeros((8, 3), np.uint8),
                  "labels": np.zeros(8, np.int64), "instance": np.zeros(8, np.int32)}
        for name, value in values.items(): np.save(room / (name + ".npy"), value)
        metadata = dict(source=dict(room_id=room_id), num_points=8, class_names=CLASSES,
                        cache_sha256={name+".npy":digest(room/(name+".npy")) for name in values})
        (room/"metadata.json").write_text(json.dumps(metadata))
    teacher = root / "teacher/office_10"
    teacher.mkdir(parents=True)
    features = np.zeros((8, 384), np.float16); features[:, 0] = 1
    for name, value in dict(teacher_features=features, valid_mask=np.ones(8, bool),
                           view_counts=np.ones(8, np.uint16), point_ids=np.arange(8, dtype=np.int32)).items():
        np.save(teacher/(name+".npy"), value)
    room = arrays / "Area_3/office_10"
    metadata = dict(schema_version=1, room_id="Area_3/office_10", num_points=8, feature_dim=384,
                    valid_points=8, source_metadata_sha256=digest(room/"metadata.json"),
                    source_room_sha256=json.loads((room/"metadata.json").read_text())["cache_sha256"],
                    artifact_sha256={p.name:digest(p) for p in teacher.glob("*.npy")})
    (teacher/"metadata.json").write_text(json.dumps(metadata))
    (teacher/"verification.json").write_text(json.dumps(dict(status="PASS", room_id="Area_3/office_10",
                                                        metadata_sha256=digest(teacher/"metadata.json"))))
    (teacher.parent/"index.json").write_text(json.dumps(dict(rooms=[dict(room_id="Area_3/office_10",
        status="VERIFIED", root="office_10", metadata_sha256=digest(teacher/"metadata.json"),
        verification_sha256=digest(teacher/"verification.json"))])))
    return arrays, teacher.parent/"index.json"


def add_source_room(h, room_id):
    room = h.arrays / room_id
    shutil.copytree(h.arrays / "Area_3/hallway_5", room)
    metadata = json.loads((room / "metadata.json").read_text())
    metadata["source"]["room_id"] = room_id
    (room / "metadata.json").write_text(json.dumps(metadata))


def update_split(h, **groups):
    split = json.loads(h.split.read_text())
    split.update(groups)
    h.split.write_text(json.dumps(split))


class Harness:
    def __init__(self, tmp_path):
        self.root = tmp_path / "workspace with spaces"
        self.root.mkdir()
        self.bin = self.root / "tools"
        self.bin.mkdir()
        self.stub = self.bin / "stub"
        self.stub.write_text(STUB); self.stub.chmod(0o755)
        for name in ("git", "nvidia-smi", "nvcc", "c++", "g++", "gcc", "make", "uv", "system-python"):
            target = self.bin/name; shutil.copy2(self.stub, target); target.chmod(0o755)
        self.ditr = self.root / "pinned ditr"
        self.prep = self.root / "pinned preprocessing"
        for path in (self.ditr, self.prep):
            (path/".git").mkdir(parents=True)
        for relative in ("pointcept/engines/train.py", "pyproject.toml", "uv.lock"):
            path=self.ditr/relative; path.parent.mkdir(parents=True, exist_ok=True); path.touch()
        for relative in ("src/aligned_data/__init__.py", "scripts/setup_aligned_data.sh", "scripts/generate_area3.sh", "pyproject.toml"):
            path=self.prep/relative; path.parent.mkdir(parents=True, exist_ok=True); path.touch()
        self.python = self.root / "prepared environment/bin/python"
        self.python.parent.mkdir(parents=True); shutil.copy2(self.stub, self.python); self.python.chmod(0o755)
        self.arrays, self.index = make_assets(self.root / "verified assets")
        self.split=self.root/"split.json"
        self.split.write_text(json.dumps(dict(train_pool=["Area_3/office_10"], val=["Area_3/hallway_5"],
                                              test=[], class_names=CLASSES)))
        self.db=self.root/"database"; self.db.mkdir()
        self.work=self.root/"managed work"
        self.run_root=self.root/"run outputs"
        self.config=self.root/"pipeline settings.env"
        self.log=self.root/"commands.jsonl"
        self.settings=dict(DB_ROOT=str(self.db), WORK_ROOT=str(self.work), GPU_ID="2", RUN_NAME="smoke",
                           SYSTEM_PYTHON=str(self.bin/"system-python"), CUDA_HOME="",
                           DITR_ROOT=str(self.ditr), PREP_ROOT=str(self.prep), TRAIN_PYTHON=str(self.python),
                           PREP_PYTHON=str(self.python), S3DIS_CACHE_ROOT=str(self.arrays), ALIGNED_INDEX=str(self.index),
                           S3DIS_SPLIT=str(self.split), RUN_ROOT=str(self.run_root), SEED="7", DISTILL_EPOCHS="2",
                           SUPERVISED_EPOCHS="2", BATCH_SIZE="2", NPOINTS="64", NUM_WORKERS="1",
                           SAMPLES_PER_EPOCH="4", VAL_SAMPLES="2", VAL_BATCH_SIZE="2", EVAL_MAX_POINTS="128")
        self.env=dict(os.environ, PATH=str(self.bin)+":/usr/bin:/bin", STUB_SOURCE=str(self.stub),
                      STUB_LOG=str(self.log), STUB_REAL_PYTHON=sys.executable,
                      STUB_DITR_ROOT=str(self.ditr), STUB_DITR_PIN=DITR_PIN, STUB_PREP_PIN=PREP_PIN,
                      STUB_CACHE_TEMPLATE=str(self.root/"verified assets"), PYTHONDONTWRITEBYTECODE="1")

    def write_config(self, **changes):
        self.settings.update({name:str(value) for name,value in changes.items()})
        # POSIX single quoting also permits literal dollar signs and spaces.
        self.config.write_text("".join(name+"='"+value.replace("'", "'\"'\"'")+"'\n" for name,value in self.settings.items()))

    def run(self, stage="train", *arguments, **changes):
        self.write_config(**changes)
        return subprocess.run(["bash", str(LAUNCHER), stage, "--config", str(self.config), *arguments],
                              cwd=self.root, env=self.env, capture_output=True, text=True, timeout=30)

    def rows(self, kind=None):
        rows=[json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []
        return [row for row in rows if row["kind"]==kind] if kind else rows


@pytest.fixture
def h(tmp_path):
    return Harness(tmp_path)


def snapshot(root):
    return {str(path.relative_to(root)):("dir" if path.is_dir() else digest(path)) for path in root.rglob("*")}


def options(row):
    args=row["args"]
    return dict(item.split("=",1) for item in args[args.index("--options")+1:])


@pytest.mark.parametrize("stdlib_only", [False, True])
def test_dryrun_with_missing_assets_and_spaces_writes_nothing(h, stdlib_only):
    if stdlib_only:
        h.env["STUB_STDLIB_ONLY"] = "1"
    h.write_config(DB_ROOT=str(h.root/"future database"), WORK_ROOT=str(h.root/"future work"),
                   DITR_ROOT=str(h.root/"future ditr"), PREP_ROOT=str(h.root/"future prep"),
                   TRAIN_PYTHON=str(h.root/"future python"), PREP_PYTHON=str(h.root/"future prep python"),
                   S3DIS_CACHE_ROOT=str(h.root/"future database/pix2point/room_arrays"),
                   ALIGNED_INDEX=str(h.root/"future database/pix2point/teacher/Area_3/index.json"))
    before=snapshot(h.root)
    result=h.run("all", "--dry-run")
    assert result.returncode==0, result.stderr
    assert snapshot(h.root)==before
    assert not h.rows()
    assert "distill.py" in result.stdout and "scratch.py" in result.stdout


@pytest.mark.parametrize("changes", [{"DB_ROOT":"/path/to/your/DB"},{"GPU_ID":"0,1"},
                                      {"NUM_WORKERS":"0"},{"NPOINTS":"2"},{"SUPERVISED_EPOCHS":"0"},
                                      {"RUN_NAME":"../escape"},{"EVAL_SPLIT":"train_pool"}])
def test_invalid_settings_fail_before_writes(h, changes):
    result=h.run("all", **changes)
    assert result.returncode!=0
    assert not h.rows() and not h.work.exists() and not h.run_root.exists()


def test_train_order_environment_and_shared_supervised_overrides(h):
    result=h.run()
    assert result.returncode==0, result.stderr+result.stdout
    rows=h.rows("runtime")
    assert [row["stage"] for row in rows]==["distill","finetune","scratch"]
    assert all(row["executable"]==str(h.python) and row["gpu"]=="2" for row in rows)
    assert all(row["pythonpath"].startswith(str(ROOT/"src")+os.pathsep+str(h.ditr)) for row in rows)
    assert all(row["eval_split"] is None for row in rows)
    assert options(rows[1])==options(rows[2])
    for row in rows:
        settings=options(row)
        assert settings["epoch"]==settings["eval_epoch"]=="2"
        assert settings["seed"]==settings["data.train.seed"]=="7"
        if row["stage"] != "distill":
            assert settings["data.val.seed"]==settings["data.test.seed"]=="7"
        assert settings["batch_size"]=="2" and settings["data.train.npoints"]=="64"
    assert not h.rows("uv") and not h.rows("prep")


def test_amp_is_explicit_and_recorded_without_changing_fp32_defaults(h):
    result=h.run('scratch',ENABLE_AMP='1')
    assert result.returncode==0,result.stderr+result.stdout
    assert options(h.rows('runtime')[0])['enable_amp']=='True'
    receipt=json.loads((h.run_root/'scratch/pipeline-settings.json').read_text())
    assert receipt['settings']['ENABLE_AMP'] is True
    # An AMP checkpoint cannot silently resume as an FP32 experiment.
    result=h.run('scratch','--resume',ENABLE_AMP='0')
    assert result.returncode!=0


def test_bad_amp_flag_fails_before_training(h):
    result=h.run('scratch',ENABLE_AMP='sometimes')
    assert result.returncode!=0 and not h.rows('runtime')


def test_deferred_validation_records_policy_and_keeps_training_schedule(h):
    result=h.run('scratch',POST_TRAIN_VAL_INTERVAL='1')
    assert result.returncode==0,result.stderr+result.stdout
    settings=options(h.rows('runtime')[0])
    assert settings['epoch']==settings['eval_epoch']=='2'
    receipt=json.loads((h.run_root/'scratch/pipeline-settings.json').read_text())
    assert receipt['settings']['POST_TRAIN_VAL_INTERVAL']==1
    result=h.run('scratch','--resume',POST_TRAIN_VAL_INTERVAL='2')
    assert result.returncode!=0


@pytest.mark.parametrize('interval',['0','3','-1','ten'])
def test_bad_deferred_interval_fails_before_training(h,interval):
    result=h.run('scratch',POST_TRAIN_VAL_INTERVAL=interval)
    assert result.returncode!=0 and not h.rows('runtime')


@pytest.mark.parametrize("stage", ["scratch", "finetune"])
def test_supervised_stages_need_no_teacher_prep_or_compiler(h, stage):
    h.index.unlink()
    (h.bin/"nvcc").unlink()
    encoder=h.root/"encoder.pth"; encoder.write_bytes(b"encoder")
    result=h.run(stage, ALIGNED_INDEX=str(h.root/"absent-index.json"),
                 PREP_PYTHON=str(h.root/"absent prep"), DISTILLED_ENCODER=str(encoder))
    assert result.returncode==0, result.stderr+result.stdout
    assert [row["stage"] for row in h.rows("runtime")]==[stage]


def test_evaluate_both_checkpoints_without_teacher_and_protect_stale_outputs(h):
    assert h.run().returncode==0
    h.index.unlink()
    result=h.run("evaluate")
    assert result.returncode==0, result.stderr+result.stdout
    evaluation = [row for row in h.rows("runtime") if row["stage"]=="evaluate"]
    assert len(evaluation)==2
    assert all(row["eval_split"]=="val" for row in evaluation)
    assert [row["eval_run"] for row in evaluation]==[
        str(h.run_root/"evaluate-finetune"), str(h.run_root/"evaluate-scratch")]
    before=len(h.rows("runtime"))
    result=h.run("evaluate")
    assert result.returncode!=0 and len(h.rows("runtime"))==before


def test_existing_outputs_block_entire_composite_before_first_stage(h):
    occupied=h.run_root/"scratch"; occupied.mkdir(parents=True); (occupied/"old.log").write_text("old")
    result=h.run("all")
    assert result.returncode!=0
    assert not h.rows()
    assert not (h.run_root/"distill").exists()


def test_first_training_failure_stops_later_stages(h):
    h.env["STUB_FAIL_STAGE"]="finetune"
    result=h.run()
    assert result.returncode!=0
    assert [row["stage"] for row in h.rows("runtime")]==["distill","finetune"]
    assert not (h.run_root/"scratch").exists()


def test_resume_is_single_stage_and_requires_matching_receipt(h):
    for stage in ("all","train","setup","cache","evaluate"):
        assert h.run(stage,"--resume").returncode!=0
    assert h.run("distill", "--resume").returncode!=0
    assert h.run("distill").returncode==0
    result=h.run("distill", "--resume")
    assert result.returncode==0, result.stderr
    assert options(h.rows("runtime")[-1])["resume"]=="True"
    calls=len(h.rows("runtime"))
    assert h.run("distill","--resume", DISTILL_EPOCHS="3").returncode!=0
    assert len(h.rows("runtime"))==calls
    h.settings["DISTILL_EPOCHS"]="2"
    value=json.loads(h.split.read_text()); value["description"]="changed split content"
    h.split.write_text(json.dumps(value))
    assert h.run("distill","--resume").returncode!=0


def test_finetune_resume_does_not_need_original_encoder(h):
    encoder=h.root/"encoder.pth"; encoder.write_bytes(b"encoder")
    assert h.run("finetune", DISTILLED_ENCODER=str(encoder)).returncode==0
    encoder.unlink()
    result=h.run("finetune","--resume")
    assert result.returncode==0, result.stderr


@pytest.mark.parametrize("problem", ["status", "source", "duplicate"])
def test_malformed_or_conflicting_cache_rejected_before_mutation(h, problem):
    data=json.loads(h.index.read_text())
    if problem=="status": data["rooms"][0]["status"]="FAILED"
    elif problem=="source":
        room=h.arrays/"Area_3/office_10"
        (room/"metadata.json").write_text((room/"metadata.json").read_text()+"\n")
    else: data["rooms"].append(data["rooms"][0].copy())
    h.index.write_text(json.dumps(data))
    result=h.run("distill")
    assert result.returncode!=0
    assert not h.rows() and not h.run_root.exists()


@pytest.mark.parametrize("problem", ["pin", "dirty"])
def test_existing_pinned_sources_are_never_repaired(h, problem):
    if problem=="pin": h.env["STUB_DITR_PIN"]="0"*40
    else: h.env["STUB_DIRTY"]=str(h.ditr)
    before=snapshot(h.ditr)
    result=h.run("train")
    assert result.returncode!=0
    assert snapshot(h.ditr)==before and not h.rows()


def test_cache_reuses_external_verified_assets_without_install_or_generation(h):
    before=snapshot(h.arrays),snapshot(h.index.parent)
    result=h.run("cache", PREP_PYTHON=str(h.root/"missing prep python"), TRAIN_PYTHON=str(h.root/"missing train python"))
    assert result.returncode==0, result.stderr
    assert (snapshot(h.arrays),snapshot(h.index.parent))==before
    assert not h.rows()


def test_missing_custom_generation_targets_fail_without_setup_mutation(h):
    h.index.unlink()
    result=h.run("all")
    assert result.returncode!=0
    assert not h.rows() and not h.work.exists()



def fresh_settings(h):
    for name in ("TRAIN_PYTHON", "PREP_PYTHON"):
        h.settings.pop(name, None)
    h.write_config(S3DIS_CACHE_ROOT=str(h.db/"pix2point/room_arrays"),
                   ALIGNED_INDEX=str(h.db/"pix2point/teacher/Area_3/index.json"))


def raw_inventory(h):
    camera_rooms=[]
    for kind,count in (("WC",2),("conferenceRoom",1),("hallway",6),("lounge",2),("office",10),("storage",2)):
        for number in range(1,count+1):
            room=f"{kind}_{number}"
            directory=h.db/f"S3DIS/Stanford3dDataset_v1.2/Area_3/{kind}_{number}/Annotations"
            directory.mkdir(parents=True)
            (directory/"floor_1.txt").write_text("0 0 0 0 0 0\n")
            if room not in {"hallway_5", "storage_2"}:
                camera_rooms.append(room)
    for kind,suffix in (("rgb","png"),("depth","png"),("pose","json")):
        directory=h.db/f"Stanford2D3DS/area_3/data/{kind}"
        directory.mkdir(parents=True)
        for index in range(3704):
            room=camera_rooms[index % len(camera_rooms)]
            (directory/f"camera_a_{room}_frame_{index}_domain_{kind}.{suffix}").write_bytes(b"fixture")


def test_all_reuses_existing_assets_and_evaluates_in_order(h):
    result=h.run("all")
    assert result.returncode==0, result.stderr+result.stdout
    assert [row["stage"] for row in h.rows("runtime")]==["distill","finetune","scratch","evaluate","evaluate"]
    assert not h.rows("clone") and not h.rows("uv") and not h.rows("prep")


def test_fresh_setup_bootstraps_uv_only_in_isolated_tools_environment(h):
    fresh_settings(h)
    (h.bin/"uv").unlink()
    result=h.run("setup")
    assert result.returncode==0, result.stderr+result.stdout
    pip=h.rows("pip")
    assert len(pip)==1 and pip[0]["executable"]==str(h.work/"envs/tools/bin/python")
    assert pip[0]["args"]==["-m","pip","install","uv==0.9.5"]
    uv=h.rows("uv")
    assert any(row["args"][0]=="sync" for row in uv)
    assert all(row["executable"]==str(h.work/"envs/tools/bin/uv") for row in uv)
    assert [row["stage"] for row in h.rows("prep")]==["setup-teacher"]
    assert not h.rows("runtime")


def test_fresh_setup_rejects_wrong_toolkit_before_creating_anything(h):
    fresh_settings(h)
    h.env["STUB_CUDA_VERSION"]="11.8"
    result=h.run("setup")
    assert result.returncode!=0 and "12.4" in result.stderr
    assert not h.rows() and not h.work.exists()


def test_prep_only_environment_setup_uses_wheels_without_nvcc(h):
    fresh_settings(h)
    h.settings["TRAIN_PYTHON"]=str(h.python)
    (h.bin/"nvcc").unlink()
    result=h.run("setup")
    assert result.returncode==0, result.stderr
    assert not any(row["args"][0]=="sync" for row in h.rows("uv"))
    assert [row["stage"] for row in h.rows("prep")]==["setup-teacher"]


def test_tools_conflict_is_detected_before_cloning(h):
    fresh_settings(h)
    (h.bin/"uv").unlink()
    tools=h.work/"envs/tools"; tools.mkdir(parents=True); (tools/"old.txt").write_text("do not touch")
    result=h.run("setup", DITR_ROOT=str(h.work/"new ditr"), PREP_ROOT=str(h.work/"new prep"))
    assert result.returncode!=0
    assert not h.rows() and not (h.work/"new ditr").exists()


@pytest.mark.parametrize("overlap", ["environment", "cache"])
def test_setup_roots_cannot_overlap_environments_or_source_cache(h, overlap):
    fresh_settings(h)
    changes={"DITR_ROOT":str(h.work/"envs/train")} if overlap=="environment" else {"WORK_ROOT":str(Path(h.settings["S3DIS_CACHE_ROOT"])/"tools")}
    result=h.run("setup", **changes)
    assert result.returncode!=0
    assert not h.rows()


@pytest.mark.parametrize("destination", ["teacher-output", "source-checkout", "teacher-checkout"])
def test_mutation_destinations_cannot_overlap_reused_cache_directories(h, destination):
    teacher=h.index.parent/"office_10"
    before=snapshot(h.arrays),snapshot(h.index.parent)
    if destination=="teacher-output":
        result=h.run("train", RUN_ROOT=str(teacher/"runs"))
    else:
        root=h.arrays if destination=="source-checkout" else teacher
        result=h.run("setup", DITR_ROOT=str(root/"new ditr"))
    assert result.returncode!=0
    assert not h.rows()
    assert (snapshot(h.arrays),snapshot(h.index.parent))==before


@pytest.mark.parametrize("target", ["source", "teacher"])
def test_cache_reuse_checks_actual_array_bytes_without_modifying_assets(h, target):
    path=h.arrays/"Area_3/office_10/xyz.npy" if target=="source" else h.index.parent/"office_10/teacher_features.npy"
    path.write_bytes(path.read_bytes()+b"corrupted")
    before=snapshot(h.arrays),snapshot(h.index.parent)
    result=h.run("cache")
    assert result.returncode!=0
    assert (snapshot(h.arrays),snapshot(h.index.parent))==before
    assert not h.rows()


def test_cache_generation_uses_only_selected_gpu_and_canonical_paths(h):
    raw_inventory(h)
    result=h.run("cache", S3DIS_CACHE_ROOT=str(h.db/"pix2point/room_arrays"),
                 ALIGNED_INDEX=str(h.db/"pix2point/teacher/Area_3/index.json"))
    assert result.returncode==0, result.stderr+result.stdout
    rows=h.rows("prep")
    assert [row["stage"] for row in rows]==["setup-teacher","area3"]
    assert all(row["gpu"]=="2" for row in rows)
    assert rows[-1]["args"][-2:]==["--device","cuda:0"]
    assert rows[-1]["pythonpath"].startswith(str(h.prep/"src"))
    assert (h.db/"pix2point/teacher/Area_3/index.json").is_file()


def test_missing_raw_data_fails_before_setup_installation(h):
    fresh_settings(h)
    result=h.run("all")
    assert result.returncode!=0
    assert not h.rows() and not h.work.exists()


def test_prepared_runtime_failure_stops_before_output_receipt(h):
    h.env["STUB_RUNTIME_FAIL"]="1"
    result=h.run("train")
    assert result.returncode!=0
    assert not h.run_root.exists() and not h.rows("runtime")


def test_unavailable_physical_gpu_stops_before_output_receipt(h):
    h.env["STUB_GPU"]="0"
    result=h.run("train")
    assert result.returncode!=0
    assert not h.run_root.exists() and not h.rows("runtime")


def test_missing_venv_support_stops_before_cloning_or_install(h):
    fresh_settings(h)
    h.env["STUB_VENV_FAIL"]="1"
    result=h.run("setup", DITR_ROOT=str(h.work/"future ditr"), PREP_ROOT=str(h.work/"future prep"))
    assert result.returncode!=0
    assert not h.work.exists() and not h.rows()


def test_symlinked_virtualenv_interpreters_keep_their_environment(h, monkeypatch):
    environment=h.root/"real virtual environment"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", "--symlinks", str(environment)], check=True)
    python=environment/"bin/python"
    assert python.is_symlink()
    for name,value in h.settings.items():
        monkeypatch.setenv(name, value)
    for name in ("TRAIN_PYTHON", "PREP_PYTHON", "SYSTEM_PYTHON"):
        monkeypatch.setenv(name, str(python))
    pipeline_class=runpy.run_path(str(ROOT/"scripts/cached_pipeline_guard.py"))["Pipeline"]
    pipeline=pipeline_class(SimpleNamespace(repo_root=str(ROOT), stage="train", config=str(h.config),
                                           dry_run=True, resume=False))
    for executable in [*pipeline.python.values(), pipeline.system_python]:
        prefix=subprocess.check_output([executable, "-c", "import sys; print(sys.prefix)"], text=True).strip()
        assert prefix==str(environment)


@pytest.mark.parametrize("stage", ["scratch", "finetune"])
def test_non_area3_supervised_rooms_need_no_teacher_or_preprocessing(h, stage):
    add_source_room(h, "Area_1/office_1")
    add_source_room(h, "Area_2/hallway_1")
    update_split(h, train_pool=["Area_1/office_1"], val=["Area_2/hallway_1"],
                 test=["Area_5/office_1"])
    h.index.unlink()
    (h.bin/"nvcc").unlink()
    encoder = h.root/"encoder.pth"
    encoder.write_bytes(b"encoder")
    result = h.run(stage, PREP_PYTHON=str(h.root/"absent prep"), DISTILLED_ENCODER=str(encoder))
    assert result.returncode==0, result.stderr+result.stdout
    assert [row["stage"] for row in h.rows("runtime")]==[stage]
    assert not h.rows("prep") and not h.rows("uv")


def test_distillation_requires_only_the_explicit_teacher_subset(h):
    update_split(h, train_pool=["Area_3/office_10", "Area_1/office_1"],
                 distill_train=["Area_3/office_10"], val=["Area_2/hallway_1"],
                 test=["Area_5/office_1"])
    result = h.run("distill", PREP_PYTHON=str(h.root/"absent prep"))
    assert result.returncode==0, result.stderr+result.stdout
    assert [row["stage"] for row in h.rows("runtime")]==["distill"]


def test_cache_reuse_checks_source_rooms_outside_the_teacher_subset(h):
    add_source_room(h, "Area_1/office_1")
    update_split(h, train_pool=["Area_3/office_10", "Area_1/office_1"],
                 distill_train=["Area_3/office_10"])
    result = h.run("cache", PREP_PYTHON=str(h.root/"absent prep"))
    assert result.returncode==0, result.stderr
    array = h.arrays/"Area_1/office_1/xyz.npy"
    array.write_bytes(array.read_bytes()+b"corrupted")
    before = snapshot(h.arrays), snapshot(h.index.parent)
    result = h.run("cache")
    assert result.returncode!=0 and "SHA256 mismatch" in result.stderr
    assert (snapshot(h.arrays), snapshot(h.index.parent))==before
    assert not h.rows()


@pytest.mark.parametrize("changes", [
    {"test": ["Area_7/office_1"]},
    {"test": ["Area_5/../office_1"]},
    {"test": ["Area_5/office_1", "Area_5/office_1"]},
    {"test": ["Area_3/office_10"]},
    {"test": ["Area_3/hallway_5"]},
    {"test": "Area_5/office_1"},
    {"distill_train": ["Area_3/hallway_5"]},
    {"distill_train": []},
    {"class_names": list(reversed(CLASSES))},
])
def test_unused_invalid_split_fields_fail_before_any_commands(h, changes):
    update_split(h, **changes)
    result = h.run("distill")
    assert result.returncode!=0
    assert not h.rows() and not h.work.exists() and not h.run_root.exists()


def test_legacy_train_alias_is_accepted(h):
    split = json.loads(h.split.read_text())
    split["train"] = split.pop("train_pool")
    h.split.write_text(json.dumps(split))
    result = h.run("scratch")
    assert result.returncode==0, result.stderr


def test_test_evaluation_uses_only_test_rooms_and_separate_outputs(h):
    add_source_room(h, "Area_5/office_1")
    update_split(h, test=["Area_5/office_1"])
    assert h.run().returncode==0
    assert h.run("evaluate").returncode==0
    validation_before = {stage: snapshot(h.run_root/stage) for stage in
                         ("evaluate-finetune", "evaluate-scratch")}
    h.index.unlink()
    shutil.rmtree(h.arrays/"Area_3")
    result = h.run("evaluate", EVAL_SPLIT="test", PREP_PYTHON=str(h.root/"absent prep"))
    assert result.returncode==0, result.stderr+result.stdout
    evaluation = h.rows("runtime")[-2:]
    assert all(row["stage"]=="evaluate" and row["eval_split"]=="test" for row in evaluation)
    assert [row["eval_run"] for row in evaluation]==[
        str(h.run_root/"evaluate-finetune-test"), str(h.run_root/"evaluate-scratch-test")]
    assert {stage: snapshot(h.run_root/stage) for stage in validation_before}==validation_before
    calls = len(h.rows("runtime"))
    result = h.run("evaluate")
    assert result.returncode!=0 and len(h.rows("runtime"))==calls


def test_test_evaluation_requires_an_explicit_nonempty_test_split(h):
    result = h.run("evaluate", EVAL_SPLIT="test")
    assert result.returncode!=0 and "nonempty test" in result.stderr
    assert not h.rows() and not h.run_root.exists()


def test_evaluation_selection_does_not_change_training_environment_or_resume(h):
    assert h.run("scratch", EVAL_SPLIT="test").returncode==0
    receipt = h.run_root/"scratch/pipeline-settings.json"
    before = receipt.read_bytes()
    result = h.run("scratch", "--resume", EVAL_SPLIT="val")
    assert result.returncode==0, result.stderr
    assert all(row["eval_split"] is None for row in h.rows("runtime"))
    assert receipt.read_bytes()==before


@pytest.mark.parametrize("stage, arguments", [
    ("setup", []), ("cache", []), ("all", []), ("all", ["--dry-run"]),
])
def test_area3_generator_rejects_missing_other_area_sources_before_mutation(h, stage, arguments):
    fresh_settings(h)
    update_split(h, train_pool=["Area_3/office_10", "Area_1/office_1"],
                 distill_train=["Area_3/office_10"])
    result = h.run(stage, *arguments)
    assert result.returncode!=0
    assert "Area_3 generator" in result.stderr and "Area_1/office_1" in result.stderr
    assert not h.rows() and not h.work.exists() and not h.run_root.exists()


def test_area3_generator_rejects_other_area_teacher_requirements_before_mutation(h):
    fresh_settings(h)
    update_split(h, train_pool=["Area_1/office_1"])
    result = h.run("all")
    assert result.returncode!=0 and "Area_3 generator" in result.stderr
    assert not h.rows() and not h.work.exists() and not h.run_root.exists()


def test_dryrun_allows_a_missing_split_manifest_without_writes(h):
    h.write_config(S3DIS_SPLIT=str(h.root/"future split.json"), EVAL_SPLIT="test")
    before = snapshot(h.root)
    result = h.run("all", "--dry-run")
    assert result.returncode==0, result.stderr
    assert snapshot(h.root)==before
    assert not h.rows()


def test_launcher_import_needs_only_the_standard_library():
    code = ("import runpy, sys\n"
            "runpy.run_path(sys.argv[1])\n"
            "assert 'numpy' not in sys.modules and 'torch' not in sys.modules\n")
    result = subprocess.run([sys.executable, "-I", "-S", "-c", code,
                             str(ROOT/"scripts/cached_pipeline_guard.py")],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode==0, result.stderr
