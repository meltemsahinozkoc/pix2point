
"""Write the P2 method grid next to the Area 3 teacher config. Does not launch training."""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SOURCE = REPO / "configs_exp" / "distill-pilot" / "teacher-area3.json"
OUT = REPO / "configs_exp" / "p2"

VARIANTS = (
    ("direct-all", {}),
    ("bilinear-all", {"patch_assignment": "bilinear"}),
    ("random-4", {"view_selection": "random", "max_views": 4}),
    ("consistency", {"view_selection": "consistency", "consistency_min_cosine": 0.5}),
    ("patch-reliability", {"reliability": "patch", "aggregation": "weighted"}),
    ("joint-reliability", {"reliability": "joint", "aggregation": "weighted"}),
    ("bilinear-joint", {"patch_assignment": "bilinear", "reliability": "joint", "aggregation": "weighted"}),
    ("consistency-joint", {"view_selection": "consistency", "reliability": "joint", "aggregation": "weighted"}),
)


def main() -> None:
    base = json.loads(SOURCE.read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    for name, changes in VARIANTS:
        config = dict(base)
        config.update(changes)
        root = str(config["target_root"])
        suffix = root.rstrip("/").split("/")[-1]
        config["target_root"] = root[:root.rfind(suffix)] + f"p2-{name}"
        path = OUT / f"teacher-area3-{name}.json"
        path.write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
        print(path)


if __name__ == "__main__":
    main()

