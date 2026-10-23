"""Compare annotation-derived point order (`s3dis.load_room`) with each `<room>.txt`, for every room.

    python scripts/audit_point_order.py [--workers 8]

Writes docs/point_identity/room_order_audit.csv (one row per room).
"""
import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src/data"))
import s3dis  # noqa: E402

FIELDS = ["area", "room", "annotation_points", "whole_points", "same_count", "same_order", "same_rows_any_order",
          "error"]


def audit(job):
    root, area, room = job
    row = dict(area=area, room=room)
    try:
        row.update(s3dis.compare_to_whole_room(s3dis.load_room(root, area, room), root))
    except ValueError as exc:
        row["error"] = str(exc).replace(str(root), "<root>")[:200]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=str(REPO / "docs/point_identity/room_order_audit.csv"))
    a = ap.parse_args()
    root = s3dis.find_root()
    jobs = [(root, area, room) for area in s3dis.list_areas(root) for room in s3dis.list_rooms(root, area)]
    with ProcessPoolExecutor(a.workers) as ex:
        rows = list(ex.map(audit, jobs))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        w.writeheader()
        w.writerows(rows)
    ok = [r for r in rows if not r.get("error")]
    print(f"rooms={len(rows)} errors={len(rows) - len(ok)} "
          f"same_order={sum(r['same_order'] for r in ok)} same_rows_any_order={sum(r['same_rows_any_order'] for r in ok)}")
    for r in rows:
        if r.get("error") or not r["same_order"]:
            print(r)


if __name__ == "__main__":
    main()
