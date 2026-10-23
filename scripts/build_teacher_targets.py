"""Project room points into their registered views and cache normalised mean DINOv2-S targets per point."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from distillation.config import read_teacher_config
from distillation.pipeline import build_targets


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--device", help="override, e.g. cpu or cuda:0")
    ap.add_argument("--no-observations", action="store_true", help="skip per point-view records (smaller cache)")
    args = ap.parse_args()
    config = read_teacher_config(args.config)
    if args.device:
        config["device"] = args.device
    summary = build_targets(config, keep_observations=not args.no_observations)
    print(json.dumps({"overall": summary["overall"], "missing_features": summary["missing_features"]}, indent=2))


if __name__ == "__main__":
    main()
