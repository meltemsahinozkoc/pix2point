"""Small, standard-library launcher for the pinned cached-DITR stages.

The shell entry sources trusted configuration. This helper validates everything
known before any setup/training mutation, and never imports the ML runtimes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ditr_dgcnn.splits import CLASS_NAMES, load_split

DITR_PIN = "f66d1dadb82e97ded7750567a043e4783305b01c"
PREP_PIN = "2bcba889f35553b06411276459e96e8fe4971857"
CLASSES = list(CLASS_NAMES)
SOURCE_ARRAYS = {"xyz.npy", "rgb.npy", "labels.npy", "instance.npy"}
TEACHER_ARRAYS = {"teacher_features.npy", "point_ids.npy", "valid_mask.npy", "view_counts.npy"}
DEFAULTS = dict(SEED=0, DISTILL_EPOCHS=47, SUPERVISED_EPOCHS=70, BATCH_SIZE=8,
                NPOINTS=1024, NUM_WORKERS=2, SAMPLES_PER_EPOCH=1024,
                VAL_SAMPLES=100, VAL_BATCH_SIZE=2, EVAL_MAX_POINTS=2048, GPU_ID=0)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2 ** 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    value = json.loads(Path(path).read_text())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def absolute(value, name, resolve=True):
    value = os.path.expandvars(os.path.expanduser(str(value)))
    if not value.strip() or "$" in value or not Path(value).is_absolute():
        raise ValueError(f"{name} must be an absolute path with no unresolved variables")
    if "/path/to/" in value:
        raise ValueError(f"Edit the {name} placeholder in your config")
    # A venv's bin/python is commonly a symlink. Resolving it would bypass
    # pyvenv.cfg and silently run the base interpreter without its packages.
    return Path(value).resolve() if resolve else Path(os.path.abspath(value))


def executable(value):
    return bool(shutil.which(str(value)))


def inside(path, parent):
    return path == parent or parent in path.parents


class Pipeline:
    def __init__(self, args):
        self.args = args
        self.repo = Path(args.repo_root).resolve()
        self.env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", GIT_OPTIONAL_LOCKS="0")
        self.eval_split = self.env.pop("EVAL_SPLIT", "val")
        if self.eval_split not in {"val", "test"}:
            raise ValueError("EVAL_SPLIT must be val or test")
        self.settings = {}
        for name, default in DEFAULTS.items():
            value = self.env.get(name, str(default))
            if not re.fullmatch(r"[0-9]+", value) or (int(value) < 1 and name not in {"SEED", "GPU_ID"}):
                raise ValueError(f"{name} must be {'nonnegative' if name in {'SEED', 'GPU_ID'} else 'positive'} integer")
            self.settings[name] = int(value)
        if self.settings["NPOINTS"] < 20:
            raise ValueError("NPOINTS must be >= 20 for the pinned DGCNN k=20")
        if self.settings["SAMPLES_PER_EPOCH"] < self.settings["BATCH_SIZE"]:
            raise ValueError("SAMPLES_PER_EPOCH must be >= BATCH_SIZE")
        self.db = absolute(self.env.get("DB_ROOT", ""), "DB_ROOT")
        run_name = self.env.get("RUN_NAME", f"cached-dgcnn-seed{self.settings['SEED']}")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name):
            raise ValueError("RUN_NAME must be one simple directory name")
        self.work = absolute(self.env.get("WORK_ROOT", self.db / "pix2point-work"), "WORK_ROOT")
        defaults = dict(PREP_ROOT=self.work / "src/aligned-data", DITR_ROOT=self.work / "src/ditr",
                        S3DIS_CACHE_ROOT=self.db / "pix2point/room_arrays",
                        ALIGNED_INDEX=self.db / "pix2point/teacher/Area_3/index.json",
                        S3DIS_SPLIT=self.repo / "configs/cached_dgcnn/area3_18train_5val.json",
                        RUN_ROOT=self.db / "pix2point-runs" / run_name)
        self.paths = {name: absolute(self.env.get(name, default), name) for name, default in defaults.items()}
        self.outputs = {name: self.paths["RUN_ROOT"] / name for name in
                        ("distill", "finetune", "scratch", "evaluate-finetune", "evaluate-scratch")}
        if self.eval_split == "test":
            for stage in ("evaluate-finetune", "evaluate-scratch"):
                self.outputs[stage] = self.paths["RUN_ROOT"] / f"{stage}-test"
        for name, default in dict(DISTILLED_ENCODER=self.outputs["distill"] / "model/encoder_last.pth",
                                  FINETUNE_CHECKPOINT=self.outputs["finetune"] / "model/model_best.pth",
                                  SCRATCH_CHECKPOINT=self.outputs["scratch"] / "model/model_best.pth").items():
            self.paths[name] = absolute(self.env.get(name, default), name)
        self.python = {name: self.env.get(name, str(self.work / f"envs/{folder}/bin/python"))
                       for name, folder in (("PREP_PYTHON", "preprocess"), ("TRAIN_PYTHON", "train"))}
        for name, value in self.python.items():
            if "/" in value:
                self.python[name] = str(absolute(value, name, resolve=False))
        self.system_python = self.env.get("SYSTEM_PYTHON", "python3.11")
        if "/" in self.system_python:
            self.system_python = str(absolute(self.system_python, "SYSTEM_PYTHON", resolve=False))
        if self.env.get("CUDA_HOME"):
            self.env["CUDA_HOME"] = str(absolute(self.env["CUDA_HOME"], "CUDA_HOME"))
        self.stages = {
            "all": ["setup", "cache", "distill", "finetune", "scratch", "evaluate-finetune", "evaluate-scratch"],
            "train": ["distill", "finetune", "scratch"],
            "evaluate": ["evaluate-finetune", "evaluate-scratch"],
        }.get(args.stage, [args.stage])
        if args.resume and args.stage not in {"distill", "finetune", "scratch"}:
            raise ValueError("--resume requires one distill, finetune, or scratch stage")
        self.env.update({name: str(path) for name, path in self.paths.items()})
        self.env.update(DISTILL_RUN=str(self.outputs["distill"]), FINETUNE_RUN=str(self.outputs["finetune"]),
                        SCRATCH_RUN=str(self.outputs["scratch"]), CUDA_VISIBLE_DEVICES=str(self.settings["GPU_ID"]))
        self.cache_ready = False
        self.teacher_prepared = False
        self.checked_runtimes = set()
        self.new_envs = []

    def required_file(self, path, description):
        if not Path(path).is_file() and not self.args.dry_run:
            raise ValueError(f"Missing {description}: {path}")

    def command(self, argv, extra=None):
        argv = [str(value) for value in argv]
        shown = (["env"] + [f"{key}={value}" for key, value in (extra or {}).items()] + argv)
        print("$ " + shlex.join(shown), flush=True)
        if not self.args.dry_run:
            subprocess.run(argv, env=dict(self.env, **(extra or {})), check=True)

    def check_checkout(self, root, pin):
        if root.exists() and (not root.is_dir() or (any(root.iterdir()) and not (root / ".git").exists())):
            raise ValueError(f"Existing checkout is not a Git repository: {root}")
        if not (root / ".git").exists():
            if "setup" not in self.stages and not self.args.dry_run:
                raise ValueError(f"Missing pinned checkout: {root}; run setup first")
            return
        revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], env=self.env, text=True).strip()
        dirty = subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], env=self.env, text=True).strip()
        if revision != pin or dirty:
            raise ValueError(f"Checkout must be clean at {pin}: {root}")

    def check_split(self):
        path = self.paths["S3DIS_SPLIT"]
        self.required_file(path, "room split")
        if not path.is_file():
            return {key: [] for key in ("train_pool", "val", "test", "distill_train")}
        return load_split(path, require_class_names=True)

    def source_metadata(self, room, allow_missing=False, full=False):
        root = self.paths["S3DIS_CACHE_ROOT"]
        nested = root / "rooms" / room
        source = nested if (nested / "metadata.json").exists() else root / room
        metadata = source / "metadata.json"
        if not metadata.is_file() and (allow_missing or self.args.dry_run):
            return None, source
        self.required_file(metadata, f"source metadata for {room}")
        value = read_json(metadata)
        hashes = value.get("cache_sha256", {})
        if not isinstance(value.get("source"), dict) or value["source"].get("room_id") != room or type(value.get("num_points")) is not int or value["num_points"] < 1:
            raise ValueError(f"Invalid source room identity/count: {metadata}")
        if not isinstance(hashes, dict) or set(hashes) != SOURCE_ARRAYS or any(not re.fullmatch(r"[a-fA-F0-9]{64}", str(h)) for h in hashes.values()):
            raise ValueError(f"Invalid source hashes: {metadata}")
        if value.get("class_names", CLASSES) != CLASSES:
            raise ValueError(f"Source class ordering differs: {metadata}")
        for filename in SOURCE_ARRAYS:
            self.required_file(source / filename, f"source array for {room}")
            if full and (source / filename).is_file() and sha256(source / filename) != hashes[filename].lower():
                raise ValueError(f"Source array SHA256 mismatch: {source / filename}")
        return value, source

    def check_cache(self, rooms, full=False):
        index_path = self.paths["ALIGNED_INDEX"]
        if not index_path.exists():
            return False, []
        index = read_json(index_path)
        if not isinstance(index.get("rooms"), list):
            raise ValueError("Teacher index must contain a rooms list")
        records = {}
        for row in index["rooms"]:
            if not isinstance(row, dict) or not isinstance(row.get("room_id"), str) or not re.fullmatch(r"Area_[1-6]/[A-Za-z0-9][A-Za-z0-9_-]*", row["room_id"]) or row["room_id"] in records:
                raise ValueError("Invalid or duplicate teacher index room")
            if row.get("status") not in {"VERIFIED", "NO_REGISTERED_VIEWS"}:
                raise ValueError(f"Unverified teacher index room: {row['room_id']}")
            records[row["room_id"]] = row
        teacher_roots = []
        for room in rooms:
            row = records.get(room, {})
            if row.get("status") != "VERIFIED":
                raise ValueError(f"Training room lacks VERIFIED teacher targets: {room}")
            value = os.path.expandvars(os.path.expanduser(str(row.get("root", ""))))
            if not value or "$" in value:
                raise ValueError(f"Invalid teacher cache root: {room}")
            root = Path(value)
            root = root if root.is_absolute() else index_path.parent / root
            teacher_roots.append(root.resolve())
            metadata_path, verification_path = root / "metadata.json", root / "verification.json"
            for path, key in ((metadata_path, "metadata_sha256"), (verification_path, "verification_sha256")):
                self.required_file(path, f"teacher metadata for {room}")
                if path.is_file() and sha256(path) != row.get(key):
                    raise ValueError(f"Teacher index {key} mismatch: {room}")
            if not metadata_path.is_file() or not verification_path.is_file():
                continue  # Only dry-run permits missing inputs.
            metadata, verified = read_json(metadata_path), read_json(verification_path)
            source, source_root = self.source_metadata(room, full=full)
            if verified.get("status") != "PASS" or verified.get("room_id") != room or verified.get("metadata_sha256") != sha256(metadata_path):
                raise ValueError(f"Teacher verification identity/hash mismatch: {room}")
            if type(metadata.get("schema_version")) is not int or metadata["schema_version"] != 1 or metadata.get("room_id") != room or metadata.get("feature_dim") != 384 or type(metadata.get("valid_points")) is not int or metadata["valid_points"] < 1:
                raise ValueError(f"Invalid dense teacher metadata: {room}")
            if source is not None and (metadata.get("num_points") != source["num_points"] or
                    metadata.get("source_metadata_sha256") != sha256(source_root / "metadata.json") or
                    metadata.get("source_room_sha256") != source["cache_sha256"]):
                raise ValueError(f"Teacher/source room identity mismatch: {room}")
            hashes = metadata.get("artifact_sha256", {})
            if not isinstance(hashes, dict) or set(hashes) != TEACHER_ARRAYS or any(not re.fullmatch(r"[a-fA-F0-9]{64}", str(h)) for h in hashes.values()):
                raise ValueError(f"Missing dense teacher artifact hashes: {room}")
            for filename in TEACHER_ARRAYS:
                self.required_file(root / filename, f"teacher array for {room}")
                if full and (root / filename).is_file() and sha256(root / filename) != hashes[filename].lower():
                    raise ValueError(f"Teacher array SHA256 mismatch: {root / filename}")
        return True, teacher_roots

    def receipt(self, stage):
        config = self.repo / "configs/cached_dgcnn"
        names = ["runtime.py", "dataset.py", f"{stage}.py"]
        if stage != "distill":
            names.append("supervised.py")
        settings = {key: value for key, value in self.settings.items() if key not in {"GPU_ID", "DISTILL_EPOCHS", "SUPERVISED_EPOCHS"}}
        settings["epochs"] = self.settings["DISTILL_EPOCHS" if stage == "distill" else "SUPERVISED_EPOCHS"]
        result = dict(schema_version=1, stage=stage, official_revision=DITR_PIN, settings=settings,
                      source_root=str(self.paths["S3DIS_CACHE_ROOT"]), split_path=str(self.paths["S3DIS_SPLIT"]),
                      split_sha256=sha256(self.paths["S3DIS_SPLIT"]) if self.paths["S3DIS_SPLIT"].is_file() else None,
                      config_sha256={name: sha256(config / name) for name in names})
        if stage == "distill":
            result["teacher_index"] = str(self.paths["ALIGNED_INDEX"])
            result["teacher_index_sha256"] = sha256(self.paths["ALIGNED_INDEX"]) if self.paths["ALIGNED_INDEX"].is_file() else None
        if stage == "finetune":
            result["encoder_path"] = str(self.paths["DISTILLED_ENCODER"])
        return result

    def check_outputs(self):
        for stage in self.stages:
            if stage not in self.outputs:
                continue
            root = self.outputs[stage]
            if root.exists() and not root.is_dir():
                raise ValueError(f"Output is not a directory: {root}")
            if self.args.resume:
                self.required_file(root / "model/model_last.pth", "full resume checkpoint")
                path = root / "pipeline-settings.json"
                self.required_file(path, "launcher settings receipt (legacy runs use the manual CLI)")
                if path.is_file():
                    previous, expected = read_json(path), self.receipt(stage)
                    if any(previous.get(key) != value for key, value in expected.items() if value is not None):
                        raise ValueError(f"Resume settings differ from pipeline-settings.json: {root}")
            elif root.exists() and any(root.iterdir()):
                raise ValueError(f"Output directory is nonempty; choose a new RUN_NAME or singular --resume: {root}")

    def preflight(self):
        p = self.paths
        selected_stages = set(self.stages)
        runs_setup = "setup" in selected_stages
        runs_cache = "cache" in selected_stages
        runs_supervised = bool(selected_stages & {"finetune", "scratch"})
        runs_evaluation = bool(selected_stages & {"evaluate-finetune", "evaluate-scratch"})
        runs_training_or_evaluation = "distill" in selected_stages or runs_supervised or runs_evaluation
        protected = [self.repo, self.db, self.work, p["PREP_ROOT"], p["DITR_ROOT"], p["S3DIS_CACHE_ROOT"], p["ALIGNED_INDEX"], p["S3DIS_SPLIT"]]
        if self.work in {self.db, self.repo} or p["PREP_ROOT"] == p["DITR_ROOT"]:
            raise ValueError("WORK_ROOT and checkout roots must be distinct")
        if inside(p["PREP_ROOT"], p["DITR_ROOT"]) or inside(p["DITR_ROOT"], p["PREP_ROOT"]):
            raise ValueError("Preprocessing and DITR checkouts must not overlap")
        if inside(self.work, p["S3DIS_CACHE_ROOT"]) or inside(p["S3DIS_CACHE_ROOT"], self.work):
            raise ValueError("WORK_ROOT must not overlap the source-room cache")
        if any(inside(path, p["RUN_ROOT"]) for path in protected) or any(inside(p["RUN_ROOT"], root) for root in [self.repo, p["PREP_ROOT"], p["DITR_ROOT"], p["S3DIS_CACHE_ROOT"]]):
            raise ValueError("RUN_ROOT must not overlap source, cache, or checkout paths")
        self.split = self.check_split()
        self.check_outputs()  # Check the complete composite before any command mutates.
        if runs_evaluation and p["S3DIS_SPLIT"].is_file() and not self.split[self.eval_split]:
            raise ValueError(f"EVAL_SPLIT={self.eval_split} requires a nonempty {self.eval_split} room list")
        needs_teacher = bool(selected_stages & {"setup", "cache", "distill"})
        teacher_roots = []
        if needs_teacher:
            self.cache_ready, teacher_roots = self.check_cache(self.split["distill_train"], full=runs_cache)
            if self.cache_ready and not runs_cache:
                print("Dry-run cache preflight: existing metadata checked; missing inputs deferred."
                      if self.args.dry_run else "Cache preflight: metadata/index identity passed; training readers verify array hashes.", flush=True)
        generation = runs_cache and not self.cache_ready
        need_prep = (runs_setup or runs_cache) and not self.cache_ready
        if need_prep and (p["S3DIS_CACHE_ROOT"] != (self.db / "pix2point/room_arrays") or p["ALIGNED_INDEX"] != (self.db / "pix2point/teacher/Area_3/index.json")):
            raise ValueError("Missing custom cache paths are reuse-only; generation requires the default DB_ROOT outputs")
        if need_prep and any(not room.startswith("Area_3/") for room in self.split["distill_train"]):
            raise ValueError("The pinned Area_3 generator cannot prepare teacher targets for other areas; provide a verified teacher cache")
        if "distill" in selected_stages and not self.cache_ready and not generation and not self.args.dry_run:
            raise ValueError("Missing teacher index; run the cache stage first")
        source_rooms = set()
        if runs_supervised or runs_cache or runs_setup:
            source_rooms.update(self.split["train_pool"])
        if "distill" in selected_stages:
            source_rooms.update(self.split["distill_train"])
        if runs_cache or runs_supervised:
            source_rooms.update(self.split["val"])
        if runs_evaluation:
            source_rooms.update(self.split[self.eval_split])
        prepares_sources = generation or (runs_setup and not self.cache_ready)
        for room in sorted(source_rooms):
            metadata, source = self.source_metadata(
                room, allow_missing=prepares_sources,
                full=runs_cache and self.cache_ready and room not in self.split["distill_train"])
            if prepares_sources and not room.startswith("Area_3/") and (
                    metadata is None or any(not (source / name).is_file() for name in SOURCE_ARRAYS)):
                raise ValueError(f"The pinned Area_3 generator cannot prepare missing source arrays for {room}; prepare that room separately")
        if generation and not self.args.dry_run:
            self.check_raw_inputs()
        for key, producer, stages in [("DISTILLED_ENCODER", "distill", {"finetune"}),
                                      ("FINETUNE_CHECKPOINT", "finetune", {"evaluate-finetune"}),
                                      ("SCRATCH_CHECKPOINT", "scratch", {"evaluate-scratch"})]:
            if selected_stages & stages and not (key == "DISTILLED_ENCODER" and self.args.resume):
                produced = self.outputs[producer] / ("model/encoder_last.pth" if producer == "distill" else "model/model_best.pth")
                if producer not in selected_stages or p[key] != produced:
                    self.required_file(p[key], key)
        needed = []
        if selected_stages - {"cache"}:
            needed.append(("TRAIN_PYTHON", "DITR_ROOT", DITR_PIN))
        if need_prep:
            needed.append(("PREP_PYTHON", "PREP_ROOT", PREP_PIN))
        for python_name, root_name, pin in needed:
            self.check_checkout(p[root_name], pin)
            if not executable(self.python[python_name]):
                if runs_setup and python_name not in os.environ:
                    target = Path(self.python[python_name]).parent.parent
                    if target.exists() and any(target.iterdir()):
                        raise ValueError(f"Refusing to modify incomplete existing environment: {target}")
                    self.new_envs.append(python_name)
                elif not self.args.dry_run:
                    raise ValueError(f"Missing {python_name}: {self.python[python_name]}; run setup or select an existing interpreter")
        self.need_prep = need_prep
        tools = self.work / "envs/tools"
        protected = [self.repo, p["PREP_ROOT"], p["DITR_ROOT"], p["S3DIS_CACHE_ROOT"], p["ALIGNED_INDEX"], p["S3DIS_SPLIT"], p["RUN_ROOT"], *teacher_roots]
        targets = [Path(self.python[name]).parent.parent for name in self.new_envs]
        if self.new_envs and not executable("uv"):
            targets.append(tools)
        if any(inside(target, root) or inside(root, target) for target in targets for root in protected):
            raise ValueError("Planned environment directories must not overlap checkouts, data, or run outputs")
        if any(inside(self.work, root) or inside(root, self.work) for root in teacher_roots):
            raise ValueError("WORK_ROOT must not overlap a teacher cache directory")
        if any(inside(p["RUN_ROOT"], root) or inside(root, p["RUN_ROOT"]) for root in teacher_roots):
            raise ValueError("RUN_ROOT must not overlap a teacher cache directory")
        clone_roots = [p[root_name] for _, root_name, _ in needed
                       if runs_setup and not (p[root_name] / ".git").exists()]
        cache_roots = [p["S3DIS_CACHE_ROOT"], *teacher_roots]
        if need_prep and not self.cache_ready:
            cache_roots.append(p["ALIGNED_INDEX"].parent)
        if any(inside(target, root) or inside(root, target) for target in clone_roots for root in cache_roots):
            raise ValueError("Planned checkout destinations must not overlap source or teacher caches")
        if self.new_envs and not executable("uv") and not executable(tools / "bin/uv") and tools.exists() and any(tools.iterdir()):
            raise ValueError(f"Refusing to modify existing tools environment without uv: {tools}")
        if runs_setup and not executable("git") and not self.args.dry_run:
            raise ValueError("Setup requires git before cloning any checkout")
        if not self.args.dry_run and (generation or runs_training_or_evaluation):
            self.check_gpu()
            if runs_training_or_evaluation and executable(self.python["TRAIN_PYTHON"]) and (p["DITR_ROOT"] / ".git").exists():
                self.check_runtime("train")
            if generation and executable(self.python["PREP_PYTHON"]) and (p["PREP_ROOT"] / ".git").exists():
                self.check_runtime("preprocess")
        cloning = runs_setup and any(not (p[root_name] / ".git").exists() for _, root_name, _ in needed)
        if (self.new_envs or cloning) and not self.args.dry_run:
            self.check_build_tools()

    def check_raw_inputs(self):
        area = self.db / "S3DIS/Stanford3dDataset_v1.2/Area_3"
        expected = {f"{kind}_{i}" for kind, count in [("WC", 2), ("conferenceRoom", 1), ("hallway", 6), ("lounge", 2), ("office", 10), ("storage", 2)] for i in range(1, count + 1)}
        if not area.is_dir() or {path.name for path in area.iterdir() if path.is_dir()} != expected:
            raise ValueError(f"Cache generation needs all 23 Area 3 annotation rooms: {area}")
        for room in expected:
            files = list((area / room / "Annotations").glob("*.txt"))
            if not files or any(path.stat().st_size == 0 for path in files):
                raise ValueError(f"Missing/empty annotation files: {area / room}")
        views = []
        pattern = re.compile(r"camera_[A-Za-z0-9]+_(?P<room>[A-Za-z]+_\d+)_frame_\d+")
        for kind, suffix in [("rgb", ".png"), ("depth", ".png"), ("pose", ".json")]:
            root = self.db / "Stanford2D3DS/area_3/data" / kind
            files = list(root.glob(f"*{suffix}"))
            ending = f"_domain_{kind}{suffix}"
            if len(files) != 3704 or any(not path.name.endswith(ending) or path.stat().st_size == 0 for path in files):
                raise ValueError(f"Cache generation needs 3704 nonempty registered {kind} files: {root}")
            stems = {path.name[:-len(ending)] for path in files}
            if any(pattern.fullmatch(stem) is None or pattern.fullmatch(stem)["room"] not in expected for stem in stems):
                raise ValueError(f"Invalid registered {kind} filename or room identity: {root}")
            views.append(stems)
        if views[0] != views[1] or views[0] != views[2]:
            raise ValueError("Registered RGB/depth/pose view identities do not match")
        if expected - {pattern.fullmatch(stem)["room"] for stem in views[0]} != {"hallway_5", "storage_2"}:
            raise ValueError("Registered inputs must cover the pinned 21 same-room camera selections")

    def check_build_tools(self):
        if not executable(self.system_python) or not executable("git"):
            raise ValueError("Fresh setup requires SYSTEM_PYTHON=Python 3.11 and git")
        version = subprocess.check_output([self.system_python, "-c", "import sys, venv, ensurepip; print('%s.%s' % sys.version_info[:2])"], text=True).strip()
        if version != "3.11":
            raise ValueError("Fresh setup requires Python 3.11")
        if "TRAIN_PYTHON" not in self.new_envs:
            return  # Preprocessing uses CUDA wheels; only DITR builds extensions.
        if not any(executable(name) for name in ("c++", "g++", "clang++")):
            raise ValueError("Fresh setup requires a C++ compiler")
        cuda_home = self.env.get("CUDA_HOME", "")
        nvcc = str(absolute(cuda_home, "CUDA_HOME") / "bin/nvcc") if cuda_home else shutil.which("nvcc")
        if not nvcc or not executable(nvcc):
            raise ValueError("Fresh setup requires a CUDA 12.4 toolkit (set CUDA_HOME)")
        version = subprocess.check_output([nvcc, "--version"], text=True)
        if not re.search(r"release\s+12\.4\b", version):
            raise ValueError("Fresh setup requires CUDA 12.4 nvcc; existing interpreters can be reused without a compiler")
        self.check_gpu()
        self.env["CUDA_HOME"] = str(Path(nvcc).resolve().parent.parent)
        self.env["PATH"] = str(Path(nvcc).parent) + os.pathsep + self.env.get("PATH", "")

    def check_gpu(self):
        if not executable("nvidia-smi"):
            raise ValueError("Execution requires a visible NVIDIA GPU (nvidia-smi unavailable)")
        indices = subprocess.check_output(["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"], text=True).split()
        if str(self.settings["GPU_ID"]) not in indices:
            raise ValueError("GPU_ID is not an available physical GPU")

    def setup(self):
        roots = [("DITR_ROOT", DITR_PIN, "https://github.com/RWTHVision/ditr.git", None)]
        if self.need_prep:
            roots.append(("PREP_ROOT", PREP_PIN, "https://github.com/meltemsahinozkoc/pix2point.git", "aligned-data-generation"))
        for name, pin, url, branch in roots:
            root = self.paths[name]
            if not (root / ".git").exists():
                self.command(["mkdir", "-p", root.parent])
                self.command(["git", "clone", *(["--branch", branch, "--single-branch"] if branch else []), url, root])
                self.command(["git", "-C", root, "checkout", "--detach", pin])
        uv = shutil.which("uv") or str(self.work / "envs/tools/bin/uv")
        if self.new_envs and not executable(uv):
            tools = self.work / "envs/tools"
            if tools.exists() and any(tools.iterdir()):
                raise ValueError(f"Refusing to modify existing tools environment without uv: {tools}")
            self.command([self.system_python, "-m", "venv", tools])
            self.command([tools / "bin/python", "-m", "pip", "install", "uv==0.9.5"])
        if "PREP_PYTHON" in self.new_envs:
            prep = self.python["PREP_PYTHON"]
            self.command([self.system_python, "-m", "venv", Path(prep).parent.parent])
            self.command([uv, "pip", "install", "--python", prep, "numpy<2"])
            self.command([uv, "pip", "install", "--python", prep, "torch==2.4.1", "torchvision==0.19.1", "--index-url", "https://download.pytorch.org/whl/cu124"])
            self.command([uv, "pip", "install", "--python", prep, "-e", self.paths["PREP_ROOT"], "numpy<2"])
        if "TRAIN_PYTHON" in self.new_envs:
            train = self.python["TRAIN_PYTHON"]
            self.command([uv, "sync", "--locked", "--project", self.paths["DITR_ROOT"], "--python", self.system_python],
                         dict(UV_PROJECT_ENVIRONMENT=str(Path(train).parent.parent)))
            self.command([uv, "pip", "install", "--python", train, "--no-deps", "-e", self.repo])
        self.command(["bash", self.repo / "scripts/setup_cached_dgcnn.sh", "--ditr-root", self.paths["DITR_ROOT"], "--python", self.python["TRAIN_PYTHON"]], self.training_env())
        if self.need_prep:
            self.setup_teacher()

    def training_env(self):
        roots = [str(self.repo / "src"), str(self.paths["DITR_ROOT"])]
        if self.env.get("PYTHONPATH"):
            roots.append(self.env["PYTHONPATH"])
        return dict(PYTHONPATH=os.pathsep.join(roots), CUDA_VISIBLE_DEVICES=str(self.settings["GPU_ID"]))

    def preprocessing_env(self):
        return dict(PYTHONPATH=str(self.paths["PREP_ROOT"] / "src") + (os.pathsep + self.env["PYTHONPATH"] if self.env.get("PYTHONPATH") else ""),
                    CUDA_VISIBLE_DEVICES=str(self.settings["GPU_ID"]))

    def check_runtime(self, kind):
        if self.args.dry_run or kind in self.checked_runtimes:
            return
        code = ("import os, sys\n"
                "assert sys.version_info[:2] == (3, 11), 'Prepared runtime requires Python 3.11'\n"
                "import torch\n"
                "assert torch.cuda.is_available(), 'Selected runtime has no usable CUDA GPU'\n")
        if kind == "train":
            code += ("from ditr_dgcnn.runtime import bootstrap\n"
                     "bootstrap(os.environ['DITR_ROOT'])\n"
                     "from ditr_dgcnn import register\nregister()\n")
            python, extra = self.python["TRAIN_PYTHON"], self.training_env()
        else:
            code += "from aligned_data import batch\n"
            python, extra = self.python["PREP_PYTHON"], self.preprocessing_env()
        print(f"Checking prepared {kind} runtime (imports/CUDA only).", flush=True)
        subprocess.run([python, "-c", code], env=dict(self.env, **extra, NO_ALBUMENTATIONS_UPDATE="1"), check=True)
        self.checked_runtimes.add(kind)

    def setup_teacher(self):
        self.command([self.python["PREP_PYTHON"], "-m", "aligned_data", "setup-teacher", "--db-root", self.db], self.preprocessing_env())
        self.teacher_prepared = True

    def train(self, stage):
        root = self.outputs[stage]
        if not self.args.resume:
            if self.args.dry_run:
                print(f"Would write settings receipt: {root / 'pipeline-settings.json'}", flush=True)
            else:
                root.mkdir(parents=True, exist_ok=True)
                with (root / "pipeline-settings.json").open("x") as stream:
                    json.dump(self.receipt(stage), stream, indent=2, sort_keys=True)
                    stream.write("\n")
        s = self.settings
        epochs = s["DISTILL_EPOCHS" if stage == "distill" else "SUPERVISED_EPOCHS"]
        options = [f"epoch={epochs}", f"eval_epoch={epochs}", f"seed={s['SEED']}",
                   f"batch_size={s['BATCH_SIZE']}", f"batch_size_val={s['VAL_BATCH_SIZE']}", f"num_worker={s['NUM_WORKERS']}",
                   f"data.train.npoints={s['NPOINTS']}", f"data.train.samples_per_epoch={s['SAMPLES_PER_EPOCH']}",
                   f"data.train.seed={s['SEED']}"]
        if stage != "distill":
            options += [f"data.val.npoints={s['NPOINTS']}", f"data.val.samples_per_epoch={s['VAL_SAMPLES']}",
                        f"data.val.seed={s['SEED']}", f"data.test.seed={s['SEED']}", f"data.test.max_points={s['EVAL_MAX_POINTS']}"]
        if self.args.resume:
            options.append("resume=True")
        self.command([self.python["TRAIN_PYTHON"], "-m", "ditr_dgcnn", "train", "--config-file",
                      self.repo / f"configs/cached_dgcnn/{stage}.py", "--options", *options], self.training_env())

    def execute(self):
        for stage in self.stages:
            print(f"[{stage}]", flush=True)
            if stage == "setup":
                self.setup()
            elif stage == "cache":
                if self.cache_ready:
                    print("Would reuse the dense cache after full source/teacher array SHA256 checks."
                          if self.args.dry_run else "Reusing dense cache: selected source/teacher array SHA256 checks passed; no preprocessing needed.", flush=True)
                    continue
                self.check_runtime("preprocess")
                if not self.teacher_prepared:
                    self.setup_teacher()
                self.command([self.python["PREP_PYTHON"], "-m", "aligned_data", "area3", "--db-root", self.db, "--device", "cuda:0"], self.preprocessing_env())
                if not self.args.dry_run:
                    cache_ready, _ = self.check_cache(self.split["distill_train"], full=True)
                    if not cache_ready:
                        raise ValueError("Cache generation did not produce a verified index")
                    other_rooms = set(self.split["train_pool"]) | set(self.split["val"])
                    for room in sorted(other_rooms - set(self.split["distill_train"])):
                        self.source_metadata(room, full=True)
            elif stage in {"distill", "finetune", "scratch"}:
                self.check_runtime("train")
                self.train(stage)
            else:
                self.check_runtime("train")
                key = "FINETUNE_CHECKPOINT" if stage == "evaluate-finetune" else "SCRATCH_CHECKPOINT"
                env = dict(self.training_env(), SEGMENTATION_CHECKPOINT=str(self.paths[key]),
                           EVAL_RUN=str(self.outputs[stage]), EVAL_SPLIT=self.eval_split)
                self.command([self.python["TRAIN_PYTHON"], "-m", "ditr_dgcnn", "test", "--config-file",
                              self.repo / "configs/cached_dgcnn/evaluate.py", "--options", f"seed={self.settings['SEED']}",
                              f"num_worker={self.settings['NUM_WORKERS']}", f"data.test.seed={self.settings['SEED']}",
                              f"data.test.max_points={self.settings['EVAL_MAX_POINTS']}"], env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["all", "setup", "cache", "train", "distill", "finetune", "scratch", "evaluate"])
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    try:
        if sys.version_info < (3, 11):
            raise ValueError("Launcher requires SYSTEM_PYTHON with Python >= 3.11")
        pipeline = Pipeline(parser.parse_args())
        pipeline.preflight()
        pipeline.execute()
    except (ValueError, OSError, subprocess.CalledProcessError) as error:
        print(f"cached pipeline: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
