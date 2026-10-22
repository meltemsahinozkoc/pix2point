"""Run the frozen DINOv2-S teacher over the registered frames of the configured rooms and cache patch features."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from distillation.config import read_teacher_config
from distillation.pipeline import extract_features


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--device", help="override, e.g. cuda:0")
    args = ap.parse_args()
    config = read_teacher_config(args.config)
    if args.device:
        config["device"] = args.device
    summary = extract_features(config)
    print(json.dumps({"rooms": len(summary["rooms"]), "determinism_checked": summary["determinism_checked"],
                      "teacher_parameters_unchanged": summary["teacher_parameters_unchanged"],
                      "s3dis_rooms_without_views": summary["view_reports"]["s3dis_rooms_without_views"],
                      "seconds": round(summary["seconds"], 1)}, indent=2))


if __name__ == "__main__":
    main()
