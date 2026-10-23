"""Train scratch DGCNN or evaluate a checkpoint on every point in held-out rooms."""
import argparse
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline.common import read_config
from baseline.runner import run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--eval-only", type=Path, metavar="CHECKPOINT")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--output-dir", help="Fresh run directory; existing directories are always refused")
    ap.add_argument("--device", help="Override configured torch device, e.g. cpu or cuda:0")
    ap.add_argument("--rgb-noise-std", type=float, help="Evaluation RGB Gaussian sigma on [0,1] colors; training requires 0")
    ap.add_argument("--noise-seed", type=int, help="Room-ID-bound corruption seed shared across models and noise levels")
    ap.add_argument("--clean-graph-replay", action="store_true", help="Eval-only ORACLE: clean-input graphs replayed on corrupted features, same checkpoint")
    args = ap.parse_args()
    if args.rgb_noise_std is not None and (not math.isfinite(args.rgb_noise_std) or args.rgb_noise_std < 0):
        ap.error("--rgb-noise-std must be finite and nonnegative")
    if args.noise_seed is not None and args.noise_seed < 0:
        ap.error("--noise-seed must be nonnegative")
    config = read_config(args.config)
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.device:
        config["device"] = args.device
    if args.rgb_noise_std is not None:
        if not __import__("math").isfinite(args.rgb_noise_std) or args.rgb_noise_std < 0:
            ap.error("--rgb-noise-std must be finite and nonnegative")
        config["rgb_noise_std"] = args.rgb_noise_std
    if args.noise_seed is not None:
        if args.noise_seed < 0:
            ap.error("--noise-seed must be nonnegative")
        config["noise_seed"] = args.noise_seed
    if args.clean_graph_replay:
        config["clean_graph_replay"] = True
    if args.allow_test and args.split != "test":
        ap.error("--allow-test is meaningful only with --split test")
    print(run(args.config, config, checkpoint=args.eval_only, split=args.split, allow_test=args.allow_test))


if __name__ == "__main__":
    main()
