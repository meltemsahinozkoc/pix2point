"""Goal A check: do S3DIS room points project onto registered 2D-3D-S frames, and in which camera convention?

CPU only. Writes report.json and overlay PNGs (image | projected S3DIS point colours | depth agreement)
to a fresh --out directory. Labels are never read for the check itself.
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline.common import write_json
from baseline.data import CachedRooms
from data import s3dis
from distillation import stanford2d3ds as s2d
from distillation.registration import check_views, render_overlay


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stanford2d3ds-root", type=Path, required=True, help="directory holding area_1, area_3, ...")
    ap.add_argument("--cache-root", type=Path, help="S3DIS room cache from scripts/prepare_baseline.py")
    ap.add_argument("--s3dis-root", type=Path, help="raw Stanford3dDataset_v1.2 (used when a room is not cached)")
    ap.add_argument("--room", action="append", required=True, help="S3DIS room id, e.g. Area_1/office_1 (repeatable)")
    ap.add_argument("--views", type=int, default=6, help="views per room, evenly spaced over the room's frames")
    ap.add_argument("--depth-tolerance", type=float, default=0.1)
    ap.add_argument("--render", type=int, default=2, help="overlay images per room")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    if args.out.exists():
        ap.error("--out exists; choose a fresh directory")
    if any(r.startswith("Area_5/") for r in args.room):
        ap.error("Area_5 stays untouched")
    if args.s3dis_root is None:
        ap.error("--s3dis-root is required (room listing, uncached rooms and the whole-room order check)")
    args.out.mkdir(parents=True)
    report = {"depth_tolerance_m": args.depth_tolerance, "rooms": {}, "areas": {}}
    cache = CachedRooms(args.cache_root) if args.cache_root else None
    views_by_area = {}
    for room_id in args.room:
        area, name = room_id.split("/")
        area_dir = args.stanford2d3ds_root / f"area_{area.split('_')[1]}"
        if area not in views_by_area:
            by_room, listing = s2d.list_views(area_dir)
            views_by_area[area] = by_room
            s3dis_rooms = (s3dis.list_rooms(args.s3dis_root, area) if args.s3dis_root else
                           sorted(p.name for p in (args.cache_root / "rooms" / area).iterdir()))
            report["areas"][area] = {**listing, "image_rooms": len(by_room),
                                     "s3dis_rooms_without_images": sorted(set(s3dis_rooms) - set(by_room)),
                                     "image_rooms_without_s3dis_room": sorted(set(by_room) - set(s3dis_rooms)),
                                     "views_per_room": {r: len(v) for r, v in sorted(by_room.items())}}
        views = views_by_area[area].get(name, [])
        if not views:
            report["rooms"][room_id] = {"error": "no registered views for this room"}
            continue
        picks = [views[i] for i in np.linspace(0, len(views) - 1, min(args.views, len(views))).round().astype(int)]
        if cache and (args.cache_root / "rooms" / room_id / "metadata.json").is_file():
            room, source = cache.get(room_id), "cache"
        else:
            room, source = s3dis.load_room(args.s3dis_root, area, name), "raw"
        result = check_views(room.xyz, room.rgb, picks, args.depth_tolerance)
        result.update({"points": len(room), "point_source": source, "room_views": len(views)})
        if args.s3dis_root:
            result["annotation_vs_whole_room_txt"] = s3dis.compare_to_whole_room(room, args.s3dis_root)
        best = result["most_consistent_convention"]
        for i, view in enumerate(picks[:args.render]):
            png = args.out / f"{area}_{name}_view{i}_{best}.png"
            render_overlay(room.xyz, room.rgb, view, best, args.depth_tolerance, png)
            result.setdefault("overlays", []).append(str(png))
        report["rooms"][room_id] = result
        summary = {c: {k: v for k, v in s.items() if k != "per_view"} for c, s in result["conventions"].items()}
        print(json.dumps({"room": room_id, "most_consistent": best, "conventions": summary}, indent=1), flush=True)
    write_json(args.out / "report.json", report)


if __name__ == "__main__":
    main()
