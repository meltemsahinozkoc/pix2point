"""Inventory S3DIS geometry separately from unverified registered 2D modalities."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline.common import DATA_ROOT, write_json
from baseline.data import readiness


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=DATA_ROOT)
    ap.add_argument("--report", type=Path)
    args = ap.parse_args()
    report = readiness(args.root)
    if args.report:
        if args.report.exists():
            ap.error("report exists; select a fresh path")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.report, report)
    print(json.dumps(report, indent=2))
    return 0 if report["geometry_ready"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
