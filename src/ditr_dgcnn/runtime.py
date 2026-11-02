"""Thin entry point around official Pointcept training and evaluation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

DITR_REVISION = "f66d1dadb82e97ded7750567a043e4783305b01c"


def bootstrap(path):
    if not path:
        raise ValueError("Set DITR_ROOT or pass --ditr-root with the official DITR checkout")
    root = Path(path).expanduser().resolve()
    if not (root / "pointcept/engines/train.py").is_file():
        raise ValueError(f"No official Pointcept trainer under {root}")
    revision = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != DITR_REVISION:
        raise ValueError(f"Expected DITR revision {DITR_REVISION}, found {revision}")
    changed = subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True
    ).strip()
    if changed:
        raise ValueError("Official DITR checkout has tracked edits; use the unchanged pinned source")
    os.environ["DITR_ROOT"] = str(root)
    sys.path.insert(0, str(root))
    return root


def _worker(cfg, stage):
    from pointcept.engines.defaults import default_setup
    cfg = default_setup(cfg)
    if stage == "train":
        from pointcept.engines.train import TRAINERS
        instance = TRAINERS.build(dict(type=cfg.train.type, cfg=cfg))
        instance.train()
    else:
        from pointcept.engines.test import TESTERS
        instance = TESTERS.build(dict(type=cfg.test.type, cfg=cfg))
        instance.test()
        from .metrics import summarize_predictions
        summarize_predictions(cfg, instance.test_loader.dataset)


def validate_run_paths(stage, cfg, options=None):
    save_path = Path(cfg.save_path)
    if not save_path.is_absolute():
        raise ValueError("save_path must be an absolute path on your data disk")
    if stage == "train" and cfg.resume:
        resume_weight = Path(cfg.weight) if cfg.weight else save_path / "model/model_last.pth"
        if not resume_weight.is_file():
            raise FileNotFoundError("resume=True requires an existing full checkpoint")
        options = dict(options or {}, weight=str(resume_weight.resolve()))
    if stage == "train" and not cfg.resume and cfg.weight is not None:
        raise ValueError("Fresh training requires weight=None; use the encoder transfer hook or resume=True")
    if stage == "train" and not cfg.resume and (save_path / "model/model_last.pth").exists():
        raise FileExistsError("Run already has a checkpoint; choose a new save_path or resume=True")
    if stage == "test" and (save_path / "result").exists():
        raise FileExistsError("Use a new evaluation save_path to avoid stale prediction reuse")
    return options


def validate_runtime_config(cfg):
    """Reject settings that the unchanged upstream loader cannot accept."""
    workers = cfg.num_worker
    if workers is not None and (type(workers) is not int or workers < 1):
        raise ValueError("num_worker must be >= 1: the upstream trainer uses persistent workers")
    if type(cfg.epoch) is not int or type(cfg.eval_epoch) is not int or min(cfg.epoch, cfg.eval_epoch) < 1:
        raise ValueError("epoch and eval_epoch must be positive integers")
    if cfg.epoch % cfg.eval_epoch:
        raise ValueError("epoch must be divisible by eval_epoch; change both for ordinary epoch counts")


def main(argv=None):
    bootstrap_parser = argparse.ArgumentParser(
        description="Cached DINOv2-S / DGCNN adapter for the pinned official DITR runtime.",
        epilog=("Pass upstream options after the stage: --config-file FILE "
                "[--options KEY=VALUE ...]. Only one GPU and one machine are supported."),
    )
    bootstrap_parser.add_argument("stage", choices=["train", "test"])
    bootstrap_parser.add_argument("--ditr-root", default=os.environ.get("DITR_ROOT"))
    early, remainder = bootstrap_parser.parse_known_args(argv)
    root = bootstrap(early.ditr_root)
    from . import register
    register()
    from pointcept.engines.defaults import default_argument_parser, default_config_parser
    from pointcept.engines.launch import launch
    from pointcept.utils.config import Config
    args = default_argument_parser().parse_args(remainder)
    if args.num_gpus != 1 or args.num_machines != 1 or args.machine_rank != 0:
        raise ValueError("This baseline currently supports one GPU per run")
    preview = Config.fromfile(args.config_file)
    if args.options:
        preview.merge_from_dict(args.options)
    validate_runtime_config(preview)
    args.options = validate_run_paths(early.stage, preview, args.options)
    cfg = default_config_parser(args.config_file, args.options)
    manifest = dict(stage=early.stage, official_repository="https://github.com/RWTHVision/ditr",
                    official_revision=DITR_REVISION, official_root=str(root),
                    config_file=str(Path(args.config_file).resolve()), seed=cfg.seed,
                    cache_mode="dense mmap; no image teacher during student training")
    (Path(cfg.save_path) / "run_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    launch(_worker, num_gpus_per_machine=1, num_machines=1,
           machine_rank=0, dist_url=args.dist_url, cfg=(cfg, early.stage))
