"""Train one Scratch or Distilled DGCNN under the November RGB robustness protocol."""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]
SPLIT = HERE / "split.json"

from ditr_dgcnn.runtime import bootstrap, main as run_ditr
from ditr_dgcnn.splits import load_split, select_labeled_rooms


def build_config(args):
    from pointcept.utils.config import Config
    from ditr_dgcnn.cache import sha256

    if (args.initialization == "finetune") != (args.encoder is not None):
        raise ValueError("Pass --encoder only for finetune. It must be the distilled encoder_last.pth.")
    if args.smoke_steps < 0:
        raise ValueError("--smoke-steps must be nonnegative")
    if args.encoder is not None and not args.encoder.is_file():
        raise FileNotFoundError(args.encoder)

    split = load_split(args.split, require_class_names=True)
    if args.split.resolve() != SPLIT and split != load_split(SPLIT, require_class_names=True):
        raise ValueError("--split must contain the same room lists as the November split.json")
    labeled = select_labeled_rooms(split["train_pool"], args.budget, subset_seed=0)
    for room in labeled + split["val"]:
        if not any((base / room / "metadata.json").is_file() for base in (args.rooms / "rooms", args.rooms)):
            raise FileNotFoundError(f"Missing prepared room {room} under {args.rooms}")
    os.environ["S3DIS_SPLIT"] = str(args.split.resolve())
    os.environ["S3DIS_CACHE_ROOT"] = str(args.rooms.resolve())
    os.environ[f"{args.initialization.upper()}_RUN"] = str(args.output.resolve())
    if args.encoder is not None:
        os.environ["DISTILLED_ENCODER"] = str(args.encoder.resolve())

    cfg = Config.fromfile(str(ROOT / "configs/cached_dgcnn" / f"{args.initialization}.py"))
    cfg.seed = args.seed
    cfg.num_worker = cfg.batch_size = cfg.batch_size_val = 8
    cfg.epoch = cfg.eval_epoch = 1 if args.smoke_steps else 70
    cfg.data.train.update(type="AppearanceBlocks", rooms=labeled, seed=args.seed, loop=1,
                          augmentation=args.augmentation, npoints=4096,
                          samples_per_epoch=args.smoke_steps * 8 or 64 * len(labeled))
    cfg.data.val.update(seed=0, npoints=4096, samples_per_epoch=8 if args.smoke_steps else 20 * len(split["val"]))
    cfg.data.test.update(seed=0, max_points=4096)
    if args.encoder is not None:
        loader = next(hook for hook in cfg.hooks if hook["type"] == "CachedEncoderLoader")
        loader["expected_sha256"] = sha256(args.encoder)
    cfg.hooks.append(dict(type="AppearanceAudit"))
    return cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ditr-root", type=Path, required=True, help="pinned official DITR checkout")
    parser.add_argument("--rooms", type=Path, required=True, help="prepared S3DIS room cache root")
    parser.add_argument("--output", type=Path, required=True, help="new run directory")
    parser.add_argument("--split", type=Path, default=SPLIT, help="copy of the November room split")
    parser.add_argument("--initialization", choices=("scratch", "finetune"), required=True)
    parser.add_argument("--encoder", type=Path, help="cached distillation encoder_last.pth for finetune")
    parser.add_argument("--budget", type=int, choices=(25, 100), required=True, help="percentage of labeled rooms")
    parser.add_argument("--seed", type=int, choices=(0, 1, 2), required=True, help="supervised training seed")
    parser.add_argument("--augmentation", choices=("on", "off"), required=True)
    parser.add_argument("--smoke-steps", type=int, default=0, help="run one short epoch with this many updates")
    args = parser.parse_args()
    bootstrap(args.ditr_root)
    # Pointcept is importable after bootstrap adds the pinned checkout.
    from experiments.appearance import train_blocks  # noqa: F401 (register the dataset and hook)

    cfg = build_config(args)
    args.output.mkdir(parents=True, exist_ok=False)
    config_path = args.output / "input_config.py"
    cfg.dump(str(config_path))
    run_ditr(["train", "--config-file", str(config_path), "--num-gpus", "1"])


if __name__ == "__main__":
    main()
