"""Distillation pretraining: DGCNN encoder + 1x1 projection aligned to cached DINOv2-S targets (masked cosine)."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from distillation.config import read_distill_config
from distillation.trainer import run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output-dir", help="fresh run directory; existing directories are refused")
    ap.add_argument("--device")
    args = ap.parse_args()
    config = read_distill_config(args.config)
    if args.output_dir:
        config["output_dir"] = args.output_dir
    if args.device:
        config["device"] = args.device
    print(run(args.config, config))


if __name__ == "__main__":
    main()
