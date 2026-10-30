"""Fine-tune a distilled DGCNN encoder for 13-class S3DIS segmentation, or evaluate a fine-tuned checkpoint."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from distillation.config import read_finetune_config
from distillation.finetune import run


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--init-encoder", help="override the config's distilled encoder checkpoint")
    ap.add_argument("--eval-only", type=Path, metavar="CHECKPOINT")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--output-dir", help="fresh run directory; existing directories are refused unless --resume")
    ap.add_argument("--resume", action="store_true", help="continue an incomplete run from last.pt")
    ap.add_argument("--device")
    args = ap.parse_args()
    config = read_finetune_config(args.config)
    for key in ("init_encoder", "output_dir", "device"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.allow_test and args.split != "test":
        ap.error("--allow-test is meaningful only with --split test")
    print(run(args.config, config, checkpoint=args.eval_only, split=args.split, allow_test=args.allow_test, resume=args.resume))


if __name__ == "__main__":
    main()
