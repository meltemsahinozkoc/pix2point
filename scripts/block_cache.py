"""Build precomputed training blocks on a CPU machine.

  keys   --config RUN/config.py --out DIR      replay the training data order (same seed,
                                               model init, DataLoader settings, per-epoch
                                               validation draws) and save every (room, seed)
  alloc  --dir DIR                             unique sorted keys + empty arrays
  build  --dir DIR --shard i --shards N        make_sample for this shard's rooms
  verify --dir DIR --log TRAIN_LOG --teacher-index INDEX
                                               distillation only: per-batch valid teacher
                                               points from the cache vs the training log
"""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DITR = Path("/home/work/minki/pix2point_full_work/src/ditr")
ROOMS = Path("/home/work/minki/pix2point_data/full-main61549c9/room_arrays")
sys.path[:0] = [str(REPO / "src"), str(DITR)]
os.environ.setdefault("DITR_ROOT", str(DITR))


def _pointcept():
    import ditr_dgcnn
    ditr_dgcnn.register()


class _KeyOnly:
    """Same index -> (room, seed) path as the training dataset, without building the block."""

    def __getitem__(self, index):
        from ditr_dgcnn.block_cache import ROOM_NUMBER
        room_id = self.room_ids[index % len(self.room_ids)]
        seed = self._sample_seed(index)
        return np.array([ROOM_NUMBER[room_id], seed], dtype=np.int64)


class _Dummy:
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return 0


def keys(config, out):
    _pointcept()
    import torch
    from torch.utils.data import DataLoader
    from pointcept.utils.config import Config
    from pointcept.engines.defaults import default_setup, worker_init_fn
    from pointcept.models import build_model
    from pointcept.datasets import build_dataset
    from pointcept.engines.train import Trainer
    cfg = default_setup(Config.fromfile(config))
    build_model(cfg.model)  # same CPU random draws as Trainer.build_model before .cuda()
    train = build_dataset(cfg.data.train)
    type(train).__getitem__ = _KeyOnly.__getitem__  # this process only; workers fork after this
    init = partial(worker_init_fn, num_workers=cfg.num_worker_per_gpu, rank=0, seed=cfg.seed) if cfg.seed is not None else None
    loader = DataLoader(train, batch_size=cfg.batch_size_per_gpu, shuffle=True, num_workers=cfg.num_worker_per_gpu,
                        sampler=None, collate_fn=np.stack, pin_memory=False, worker_init_fn=init,
                        drop_last=True, persistent_workers=True)
    val = None
    if cfg.evaluate:
        real = Trainer.build_val_loader(SimpleNamespace(cfg=cfg))
        if real is not None:
            if type(real.sampler).__name__ != "SequentialSampler":
                raise SystemExit(f"Unexpected validation sampler {type(real.sampler).__name__}")
            val = DataLoader(_Dummy(len(real.dataset)), batch_size=real.batch_size, shuffle=False,
                             num_workers=real.num_workers, collate_fn=lambda b: 0, pin_memory=False,
                             worker_init_fn=real.worker_init_fn, drop_last=real.drop_last,
                             persistent_workers=real.persistent_workers)
            del real
    epochs = int(cfg.eval_epoch)
    started = time.time()
    schedule = []
    for epoch in range(epochs):
        batches = [batch for batch in loader]
        schedule.append(np.stack(batches))
        if val is not None:
            for _ in val:
                pass
        print(json.dumps(dict(stage="keys-epoch", epoch=epoch + 1, of=epochs, batches=len(batches),
                              sec=round(time.time() - started, 1))), flush=True)
    schedule = np.stack(schedule)  # (epochs, iters, batch, 2)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "schedule.npy", schedule)
    (out / "schedule.json").write_text(json.dumps(dict(
        config=str(config), epochs=epochs, iters=int(schedule.shape[1]), batch=int(schedule.shape[2]),
        npoints=int(cfg.data.train.npoints), block=float(cfg.data.train.get("block_size", 1.5)),
        voxel=float(cfg.data.train.get("voxel_size", .02)), seed=cfg.seed, evaluate=bool(cfg.evaluate),
        torch=torch.__version__), indent=2))


def alloc(directory):
    d = Path(directory)
    meta = json.loads((d / "schedule.json").read_text())
    schedule = np.load(d / "schedule.npy")
    flat = schedule.reshape(-1, 2).astype(np.uint64)
    k = np.unique((flat[:, 0] << np.uint64(32)) | flat[:, 1])
    np.save(d / "keys.npy", k)
    n = meta["npoints"]
    np.lib.format.open_memmap(d / "indices.npy", mode="w+", dtype=np.int32, shape=(len(k), n)).flush()
    np.lib.format.open_memmap(d / "origins.npy", mode="w+", dtype=np.float64, shape=(len(k), 3)).flush()
    np.save(d / "done.npy", np.zeros(len(k), bool))
    (d / "meta.json").write_text(json.dumps(dict(meta, rows=int(len(k)), samples=int(len(flat))), indent=2))
    print(json.dumps(dict(stage="alloc", rows=int(len(k)), samples=int(len(flat)))), flush=True)


def _room(room_id):
    from ditr_dgcnn._vendor.data.s3dis import Room
    path = ROOMS / room_id
    if (ROOMS / "rooms" / room_id / "metadata.json").is_file():
        path = ROOMS / "rooms" / room_id
    a = {name: np.load(path / f"{name}.npy", mmap_mode="r") for name in ("xyz", "rgb", "labels", "instance")}
    area, name = room_id.split("/")
    return Room(area, name, a["xyz"], a["rgb"], a["labels"], a["instance"])


def build(directory, shard, shards):
    _pointcept()
    from ditr_dgcnn.sampling import make_sample
    from ditr_dgcnn.block_cache import ROOM_NUMBER
    d = Path(directory)
    meta = json.loads((d / "meta.json").read_text())
    k = np.load(d / "keys.npy")
    rooms = (k >> np.uint64(32)).astype(np.int64)
    seeds = (k & np.uint64(0xFFFFFFFF)).astype(np.int64)
    names = {v: r for r, v in ROOM_NUMBER.items()}
    present, counts = np.unique(rooms, return_counts=True)
    order = present[np.argsort(-counts, kind="stable")]
    mine = order[shard::shards]
    indices = np.load(d / "indices.npy", mmap_mode="r+")
    origins = np.load(d / "origins.npy", mmap_mode="r+")
    started = time.time()
    done_rows = []
    for number in mine:
        room_id = names[int(number)]
        room = _room(room_id)
        rows = np.flatnonzero(rooms == number)
        for row in rows:
            _, _, info = make_sample(room, n=meta["npoints"], block=meta["block"], voxel=meta["voxel"], seed=int(seeds[row]))
            indices[row] = np.asarray(info["indices"], dtype=np.int32)
            origins[row] = np.asarray(info["origin"], dtype=np.float64)
        done_rows.append(rows)
        print(json.dumps(dict(stage="build-room", shard=shard, room=room_id, rows=int(len(rows)),
                              sec=round(time.time() - started, 1))), flush=True)
    indices.flush(); origins.flush()
    rows = np.concatenate(done_rows) if done_rows else np.empty(0, np.int64)
    np.save(d / f"done_shard{shard}.npy", rows)
    print(json.dumps(dict(stage="build-done", shard=shard, rows=int(len(rows)))), flush=True)


def finish(directory, shards):
    d = Path(directory)
    k = np.load(d / "keys.npy")
    done = np.zeros(len(k), bool)
    for shard in range(shards):
        done[np.load(d / f"done_shard{shard}.npy")] = True
    np.save(d / "done.npy", done)
    print(json.dumps(dict(stage="finish", rows=int(len(k)), done=int(done.sum()))), flush=True)


def verify(directory, log, teacher_index):
    """Distillation: valid teacher points per batch rebuilt from the cache vs the training log."""
    from ditr_dgcnn.block_cache import ROOM_NUMBER, key_of
    d = Path(directory)
    schedule = np.load(d / "schedule.npy")
    k = np.load(d / "keys.npy"); idx = np.load(d / "indices.npy", mmap_mode="r"); done = np.load(d / "done.npy")
    names = {v: r for r, v in ROOM_NUMBER.items()}
    roots = {r["room_id"]: r.get("root") for r in json.loads(Path(teacher_index).read_text())["rooms"]}
    masks = {}
    logged = {}
    for m in re.finditer(r"Train: \[(\d+)/\d+\]\[(\d+)/\d+\][^\n]*?valid_points: ([\d.]+)", Path(log).read_text(errors="replace")):
        logged[(int(m.group(1)), int(m.group(2)))] = int(round(float(m.group(3))))
    checked = mismatched = 0
    for (epoch, it), value in sorted(logged.items()):
        if not (it <= 30 or it % 200 == 0):
            continue
        total = 0
        for room_number, seed in schedule[epoch - 1, it - 1]:
            room_id = names[int(room_number)]
            pos = int(np.searchsorted(k, key_of(room_id, seed)))
            if not done[pos]:
                total = None; break
            if room_id not in masks:
                masks[room_id] = np.load(Path(roots[room_id]) / "valid_mask.npy", mmap_mode="r")
            total += int(np.asarray(masks[room_id])[np.asarray(idx[pos], np.int64)].sum())
        if total is None:
            continue
        checked += 1
        if total != value:
            mismatched += 1
            if mismatched <= 5:
                print(json.dumps(dict(stage="verify-mismatch", epoch=epoch, iter=it, cache=total, log=value)), flush=True)
    print(json.dumps(dict(stage="verify", checked=checked, mismatched=mismatched)), flush=True)
    return mismatched == 0 and checked > 0


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("keys", "alloc", "build", "finish", "verify"))
    p.add_argument("--config"); p.add_argument("--out"); p.add_argument("--dir")
    p.add_argument("--shard", type=int, default=0); p.add_argument("--shards", type=int, default=1)
    p.add_argument("--log"); p.add_argument("--teacher-index")
    a = p.parse_args()
    if a.command == "keys":
        keys(a.config, a.out)
    elif a.command == "alloc":
        alloc(a.dir)
    elif a.command == "build":
        build(a.dir, a.shard, a.shards)
    elif a.command == "finish":
        finish(a.dir, a.shards)
    else:
        sys.exit(0 if verify(a.dir, a.log, a.teacher_index) else 1)


if __name__ == "__main__":
    main()
