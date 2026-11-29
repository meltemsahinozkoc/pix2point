"""Prepare follow-up targets: rgbd_guided teacher caches and SLIC region caches.

  identity --room R      guidance off must reproduce the baseline cache
  run --shard i --shards N --what rgbd,regions
  seal                   write teacher/rgbd_guided/index.json and regions/slic150/index.json
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aligned_data.config import sha256, write_json  # noqa: E402
from patch_alignment import followup_targets as ft  # noqa: E402
from patch_alignment import followup_regions as fr  # noqa: E402

ROOT = Path("/home/work/minki/pix2point_data/full-main61549c9")
TEACHER = ROOT / "teacher"
REGIONS = ROOT / "regions/slidr_slic150"
METHOD = "rgbd_guided"
TEST_AREA = "Area_5/"


def rooms():
    index = json.loads((TEACHER / "baseline/index.json").read_text())
    return [row for row in index["rooms"] if row["status"] == "VERIFIED"]


def log(message):
    print(message, flush=True)


def identity(room_id):
    row = next(r for r in rooms() if r["room_id"] == room_id)
    out = Path(tempfile.mkdtemp(prefix="followup_identity_", dir="/tmp")) / "rgbd"
    ft.process_room(row["root"], row["room_cache"], rgbd_dest=out, identity=True, log=log)
    ours = np.load(out / "teacher_features.npy").astype(np.float32)
    base = np.load(Path(row["root"]) / "teacher_features.npy").astype(np.float32)
    valid = np.load(Path(row["root"]) / "valid_mask.npy")
    diff = float(np.abs(ours - base).max())
    unit = lambda x: x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    cos = (unit(ours[valid]) * unit(base[valid])).sum(1)
    result = dict(room_id=room_id, points=int(valid.sum()), max_abs_diff=diff, min_cosine=float(cos.min()),
                  mean_cosine=float(cos.mean()), status="PASS" if diff < 2e-3 and cos.min() > 0.9999 else "FAIL")
    shutil.rmtree(out.parent)
    log(json.dumps(result))
    return result


def _claim(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    stream = path.open("a")
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        stream.close()
        return None
    return stream


def _ready(folder):
    return (folder / "verification.json").is_file()


def _prepare(folder):
    """Move an interrupted partial output aside (never delete it)."""
    if folder.exists() and not _ready(folder) and any(folder.iterdir()):
        aside = folder.parent / f"_partial_{folder.name}_{int(time.time())}"
        folder.rename(aside)
        log(json.dumps(dict(stage="partial-moved-aside", source=str(folder), target=str(aside))))


def run(shard, shards, what, device):
    todo = rooms()
    todo.sort(key=lambda r: -r["num_points"])
    mine = todo[shard::shards]
    failures = []
    for row in mine:
        room = row["room_id"]
        rgbd = TEACHER / METHOD / room if "rgbd" in what else None
        region = REGIONS / room if ("regions" in what and not room.startswith(TEST_AREA)) else None
        if rgbd is not None and _ready(rgbd):
            rgbd = None
        if region is not None and _ready(region):
            region = None
        if rgbd is None and region is None:
            continue
        lock = _claim(ROOT / "followup-locks" / (room.replace("/", "__") + ".lock"))
        if lock is None:
            continue
        try:
            for folder in (rgbd, region):
                if folder is not None:
                    _prepare(folder)
            started = time.monotonic()
            if rgbd is not None:
                ft.process_room(row["root"], row["room_cache"], rgbd_dest=rgbd, device=device, log=log)
            if region is not None:
                fr.process_regions(row["root"], row["room_cache"], region, device=device, log=log)
            log(json.dumps(dict(stage="followup-room-done", room_id=room, rgbd=rgbd is not None,
                                regions=region is not None, seconds=round(time.monotonic() - started, 1))))
        except Exception as error:  # keep the shard going; the room stays unsealed
            failures.append(room)
            log(json.dumps(dict(stage="followup-room-failed", room_id=room, error=repr(error)[:500])))
        finally:
            lock.close()
    if failures:
        raise SystemExit(f"{len(failures)} rooms failed: {failures[:5]}")


def seal():
    pending = [r["room_id"] for r in rooms() if not _ready(TEACHER / METHOD / r["room_id"])]
    if pending:
        raise SystemExit(f"rgbd_guided incomplete: {len(pending)} rooms")
    ft.seal_index(TEACHER, METHOD)
    rows = []
    for r in rooms():
        if r["room_id"].startswith(TEST_AREA):
            continue
        folder = REGIONS / r["room_id"]
        if not _ready(folder):
            raise SystemExit(f"regions incomplete: {r['room_id']}")
        proof = json.loads((folder / "verification.json").read_text())
        if proof["metadata_sha256"] != sha256(folder / "metadata.json"):
            raise SystemExit(f"region metadata changed: {r['room_id']}")
        meta = json.loads((folder / "metadata.json").read_text())
        rows.append(dict(room_id=r["room_id"], root=str(folder), num_regions=meta["num_regions"],
                         num_observations=meta["num_observations"], metadata_sha256=proof["metadata_sha256"]))
    write_json(REGIONS / "index.json", dict(schema_version=2, complete=True, policy=fr.POLICY, rooms=rows))
    log(json.dumps(dict(stage="followup-sealed", rgbd_rooms=len(rooms()), region_rooms=len(rows))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("identity"); p.add_argument("--room", required=True)
    p = sub.add_parser("run"); p.add_argument("--shard", type=int, default=0); p.add_argument("--shards", type=int, default=1)
    p.add_argument("--what", default="rgbd,regions"); p.add_argument("--device", default="cuda:0")
    sub.add_parser("seal")
    args = parser.parse_args()
    if args.command == "identity":
        result = identity(args.room)
        raise SystemExit(0 if result["status"] == "PASS" else 1)
    if args.command == "run":
        run(args.shard, args.shards, args.what.split(","), args.device)
    else:
        seal()


if __name__ == "__main__":
    main()
