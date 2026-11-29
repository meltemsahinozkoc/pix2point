"""Why did DITR find nearest-patch assignment better than bilinear? (CPU diagnostic)

Same views, same points, same raw DINOv2 maps of the shared baseline cache:
  direct   token of the patch containing the projected pixel (DITR Sec. 3.1, floor(u*grid/W))
  bilinear grid_sample-equivalent blend of the four patch centers (align_corners=False, border)
Two aggregations:
  A  one random visible view per point (DITR protocol; reservoir sampling, seed 0)
  B  mean over all visible views (our baseline protocol)
Label-free features are scored with a nearest-class-mean classifier: class means of the
unit features from training areas (1,2,3,4,6; 10% uniform point sample per room, seed 0),
then every Area 5 point is classified by maximum cosine.

  protos --shard i --shards N   class sums from training rooms
  combine                       prototypes
  eval --shard i --shards N     per-point predictions and strata for every Area 5 point
  report                        tables
"""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path("/home/work/minki/pix2point_data/full-main61549c9")
OUT = Path("/home/work/minki/pix2point_full_s3dis/logs/diag_patch_assignment")
CLASSES = 13
METHODS = ("A_direct", "A_bilinear", "B_direct", "B_bilinear")


def rooms():
    index = json.loads((ROOT / "teacher/baseline/index.json").read_text())
    return sorted((r for r in index["rooms"] if r["status"] == "VERIFIED"), key=lambda r: -r["num_points"])


def corners(uv, wh, grid):
    w, h = wh
    gx = np.clip((uv[:, 0].astype(np.float64) + 0.5) / w * grid - 0.5, 0, grid - 1)
    gy = np.clip((uv[:, 1].astype(np.float64) + 0.5) / h * grid - 0.5, 0, grid - 1)
    x0, y0 = np.floor(gx).astype(np.int64), np.floor(gy).astype(np.int64)
    x1, y1 = np.minimum(x0 + 1, grid - 1), np.minimum(y0 + 1, grid - 1)
    wx, wy = gx - x0, gy - y0
    cells = np.stack([y0 * grid + x0, y0 * grid + x1, y1 * grid + x0, y1 * grid + x1], 1)
    weights = np.stack([(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx], 1).astype(np.float32)
    return cells, weights


def direct_cell(uv, wh, grid):
    w, h = wh
    fx = uv[:, 0].astype(np.float64) * grid / w
    fy = uv[:, 1].astype(np.float64) * grid / h
    cx = np.clip(np.floor(fx).astype(np.int64), 0, grid - 1)
    cy = np.clip(np.floor(fy).astype(np.int64), 0, grid - 1)
    offset = np.hypot(fx - cx - 0.5, fy - cy - 0.5)  # 0 at the patch center, ~0.707 at a corner
    return cy * grid + cx, offset.astype(np.float32)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def room_features(row, tracked, seed):
    """Per tracked point: A features (one random view) and B sums (all views)."""
    base = Path(row["root"])
    views = json.loads((base / "views.json").read_text())
    grid = None
    k = len(tracked)
    position = np.full(row["num_points"], -1, np.int64)
    position[tracked] = np.arange(k)
    rng = np.random.default_rng(seed)
    seen = np.zeros(k, np.int64)
    a_dir = np.zeros((k, 384), np.float16)
    a_bil = np.zeros((k, 384), np.float16)
    a_off = np.full(k, np.nan, np.float32)
    b_dir = np.zeros((k, 384), np.float32)
    b_bil = np.zeros((k, 384), np.float32)
    for view in views:
        with np.load(base / view["geometry"], allow_pickle=False) as match:
            ids, uv = match["point_ids"].astype(np.int64), match["uv"]
        pos = position[ids]
        keep = pos >= 0
        if not keep.any():
            continue
        pos_all, uv_all = pos[keep], uv[keep]
        fmap = np.load(base / view["feature_map"], allow_pickle=False)
        grid = fmap.shape[1]
        tokens = np.ascontiguousarray(fmap.reshape(384, -1).T, dtype=np.float32)
        wh = tuple(view["original_wh"])
        seen[pos_all] += 1
        draw = rng.random(len(pos_all))
        for s in range(0, len(pos_all), 32768):
            pos, uv = pos_all[s:s + 32768], uv_all[s:s + 32768]
            cells, weights = corners(uv, wh, grid)
            bil = tokens[cells[:, 0]] * weights[:, 0, None]
            for c in range(1, 4):
                bil += tokens[cells[:, c]] * weights[:, c, None]
            dcell, off = direct_cell(uv, wh, grid)
            dirf = tokens[dcell]
            b_dir[pos] += dirf
            b_bil[pos] += bil
            take = draw[s:s + 32768] < 1.0 / seen[pos]
            a_dir[pos[take]] = unit(dirf[take])
            a_bil[pos[take]] = unit(bil[take])
            a_off[pos[take]] = off[take]
    for b in (b_dir, b_bil):
        b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    return dict(valid=seen > 0, views=seen, a_dir=a_dir, a_bil=a_bil, a_off=a_off, b_dir=b_dir, b_bil=b_bil)


def shard_rows(shard, shards, test):
    rows = [r for r in rooms() if r["room_id"].startswith("Area_5/") == test]
    return rows[shard::shards]


def protos(shard, shards):
    out = OUT / "protos"; out.mkdir(parents=True, exist_ok=True)
    for row in shard_rows(shard, shards, test=False):
        dest = out / (row["room_id"].replace("/", "__") + ".npz")
        if dest.exists():
            continue
        t = time.time()
        labels = np.load(Path(row["room_cache"]) / "labels.npy")
        rng = np.random.default_rng(0)
        tracked = np.sort(rng.choice(row["num_points"], max(1, row["num_points"] // 10), replace=False))
        f = room_features(row, tracked, seed=0)
        lab = labels[tracked]
        sums = {}
        for m, key in zip(METHODS, ("a_dir", "a_bil", "b_dir", "b_bil")):
            s = np.zeros((CLASSES, 384), np.float64)
            np.add.at(s, lab[f["valid"]], f[key][f["valid"]].astype(np.float64))
            sums[m] = s
        np.savez(dest.with_suffix(".tmp.npz"), counts=np.bincount(lab[f["valid"]], minlength=CLASSES), **sums)
        dest.with_suffix(".tmp.npz").rename(dest)
        print(json.dumps(dict(stage="protos-room", room=row["room_id"], sec=round(time.time() - t, 1))), flush=True)


def combine():
    files = sorted((OUT / "protos").glob("*.npz"))
    expected = len([r for r in rooms() if not r["room_id"].startswith("Area_5/")])
    if len(files) != expected:
        sys.exit(f"protos incomplete: {len(files)}/{expected}")
    total = {m: np.zeros((CLASSES, 384)) for m in METHODS}
    counts = np.zeros(CLASSES, np.int64)
    for f in files:
        with np.load(f) as z:
            counts += z["counts"]
            for m in METHODS:
                total[m] += z[m]
    np.savez(OUT / "prototypes.npz", counts=counts, **{m: unit(total[m]) for m in METHODS})
    print(json.dumps(dict(stage="prototypes", rooms=len(files), counts=counts.tolist())), flush=True)


def boundary_flags(xyz, labels, radius=0.05):
    from scipy.spatial import cKDTree
    tree = cKDTree(xyz)
    dist, idx = tree.query(xyz, k=9, distance_upper_bound=radius, workers=1)
    found = np.isfinite(dist)
    idx = np.where(found, idx, 0)
    return np.any(found & (labels[idx] != labels[:, None]), axis=1)


def evaluate(shard, shards):
    out = OUT / "eval"; out.mkdir(parents=True, exist_ok=True)
    with np.load(OUT / "prototypes.npz") as z:
        proto = {m: z[m].astype(np.float32) for m in METHODS}
    for row in shard_rows(shard, shards, test=True):
        dest = out / (row["room_id"].replace("/", "__") + ".npz")
        if dest.exists():
            continue
        t = time.time()
        cache = Path(row["room_cache"])
        labels = np.load(cache / "labels.npy")
        xyz = np.load(cache / "xyz.npy").astype(np.float64)
        tracked = np.arange(row["num_points"])
        f = room_features(row, tracked, seed=0)
        n = row["num_points"]
        result = dict(label=labels.astype(np.int8), valid=f["valid"], views=np.minimum(f["views"], 65535).astype(np.uint16),
                      boundary=boundary_flags(xyz, labels), a_offset=f["a_off"].astype(np.float16),
                      a_cos=np.zeros(n, np.float16), b_cos=np.zeros(n, np.float16),
                      **{"pred_" + m: np.zeros(n, np.int8) for m in METHODS})
        for s in range(0, n, 262144):
            sl = slice(s, s + 262144)
            chunk = {key: f[key][sl].astype(np.float32) for key in ("a_dir", "a_bil", "b_dir", "b_bil")}
            result["a_cos"][sl] = np.sum(chunk["a_dir"] * chunk["a_bil"], 1)
            result["b_cos"][sl] = np.sum(chunk["b_dir"] * chunk["b_bil"], 1)
            for m, key in zip(METHODS, ("a_dir", "a_bil", "b_dir", "b_bil")):
                result["pred_" + m][sl] = np.argmax(chunk[key] @ proto[m].T, axis=1)
        np.savez_compressed(dest.with_suffix(".tmp.npz"), **result)
        dest.with_suffix(".tmp.npz").rename(dest)
        print(json.dumps(dict(stage="eval-room", room=row["room_id"], sec=round(time.time() - t, 1))), flush=True)


def scores(label, pred):
    cm = np.bincount(label * CLASSES + pred, minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
    tp = np.diag(cm); union = cm.sum(0) + cm.sum(1) - tp
    present = union > 0
    return dict(points=int(cm.sum()), acc=float(tp.sum() / max(cm.sum(), 1)),
                miou=float((tp[present] / union[present]).mean()) if present.any() else float("nan"))


def report():
    files = sorted((OUT / "eval").glob("*.npz"))
    expected = len([r for r in rooms() if r["room_id"].startswith("Area_5/")])
    if len(files) != expected:
        sys.exit(f"eval incomplete: {len(files)}/{expected}")
    keys = ["label", "valid", "boundary", "a_offset", "a_cos", "b_cos", "views"] + ["pred_" + m for m in METHODS]
    data = {k: [] for k in keys}
    for f in files:
        with np.load(f) as z:
            for k in keys:
                data[k].append(z[k])
    d = {k: np.concatenate(v) for k, v in data.items()}
    v = d["valid"]
    lab = d["label"].astype(np.int64)
    rows = []

    def add(name, mask):
        mask = mask & v
        row = dict(stratum=name, points=int(mask.sum()))
        for m in METHODS:
            s = scores(lab[mask], d["pred_" + m][mask].astype(np.int64))
            row[m + "_acc"], row[m + "_miou"] = s["acc"], s["miou"]
        rows.append(row)

    add("all visible Area 5 points", np.ones_like(v))
    add("3D boundary (other label within 5 cm)", d["boundary"])
    add("3D interior", ~d["boundary"])
    off = d["a_offset"].astype(np.float32)
    for lo, hi in ((0, .15), (.15, .3), (.3, .45), (.45, .71)):
        add(f"A: offset from patch center [{lo},{hi})", (off >= lo) & (off < hi))
    for name, key in (("A", "a_cos"), ("B", "b_cos")):
        c = d[key].astype(np.float32)
        for lo, hi in ((-1, .8), (.8, .9), (.9, .95), (.95, .99), (.99, 1.01)):
            add(f"{name}: cos(direct, bilinear) [{lo},{hi})", (c >= lo) & (c < hi))
    for lo, hi in ((1, 2), (2, 5), (5, 20), (20, 100000)):
        add(f"views per point [{lo},{hi})", (d["views"] >= lo) & (d["views"] < hi))
    (OUT / "report.json").write_text(json.dumps(rows, indent=1))
    for r in rows:
        print(json.dumps(r), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("protos", "combine", "eval", "report"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    a = p.parse_args()
    {"protos": lambda: protos(a.shard, a.shards), "combine": combine,
     "eval": lambda: evaluate(a.shard, a.shards), "report": report}[a.command]()


if __name__ == "__main__":
    main()
