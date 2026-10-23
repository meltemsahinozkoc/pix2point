"""Create fixed room splits and NAS caches, leaving Area_5 uncached by default."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline.common import read_config, sha256
from baseline.data import prepare, synthetic_fixture


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--synthetic-smoke", action="store_true", help="Create a marked tiny NAS fixture; never a baseline")
    ap.add_argument("--include-test", action="store_true", help="Cache Area_5 only after validation protocol is frozen")
    ap.add_argument("--allow-test", action="store_true", help="Explicitly authorize final test-data preparation")
    args = ap.parse_args()
    config = read_config(args.config)
    if args.include_test != args.allow_test:
        ap.error("Final test preparation requires both --include-test --allow-test")
    root = Path(config["data_root"])
    if args.synthetic_smoke:
        if config["kind"] != "SYNTHETIC_SMOKE":
            ap.error("--synthetic-smoke requires kind=SYNTHETIC_SMOKE")
        if not root.exists():
            synthetic_fixture(root)
        elif not (root / "SYNTHETIC_SMOKE.json").is_file():
            ap.error("Refusing to overwrite an existing unmarked dataset directory")
    path = prepare(config, include_test=args.include_test)
    manifest = json.loads(path.read_text())
    print(json.dumps({"manifest": str(path), "manifest_sha256": sha256(path), "kind": config["kind"],
                      "train_pool_rooms": len(manifest["train_pool"]), "val_rooms": len(manifest["val"]),
                      "test_rooms": len(manifest["test"]), "test_cached_by_this_command": args.include_test,
                      "label_subset_rooms": {k: len(v) for k, v in manifest["label_subsets"].items()}}, indent=2))


if __name__ == "__main__":
    main()
