"""Save every-point predictions of a fine-tuned checkpoint for a few validation rooms (inputs: XYZRGB only)."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline.common import write_json
from baseline.data import CachedRooms
from distillation.finetune import build_model, predict_room


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="fine-tuning run directory with best.pt")
    ap.add_argument("--room", action="append", help="validation room id (repeatable); default: first two val rooms")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.out.exists():
        ap.error("--out exists; choose a fresh directory")
    config = json.loads((args.run / "config.json").read_text())
    manifest = json.loads((args.run / "manifest.json").read_text())
    rooms = args.room or manifest["val"][:2]
    if not set(rooms) <= set(manifest["val"]):
        ap.error("prediction examples come from validation rooms only")
    device = torch.device(args.device)
    model = build_model(config, device)
    saved = torch.load(args.run / "best.pt", map_location=device, weights_only=True)
    model.load_state_dict(saved["model"])
    cache = CachedRooms(Path(config["cache_root"]))
    args.out.mkdir(parents=True)
    for room_id in rooms:
        room = cache.get(room_id)
        pred = predict_room(model, room, config, device)
        name = room_id.replace("/", "_")
        np.savez_compressed(args.out / f"{name}.npz", xyz=np.asarray(room.xyz, np.float32),
                            rgb=np.asarray(room.rgb), labels=np.asarray(room.labels), pred=pred)
        print(f"{room_id}: accuracy {float((pred == np.asarray(room.labels)).mean()):.4f}", flush=True)
    write_json(args.out / "predictions.json", {"run": str(args.run.resolve()), "checkpoint_epoch": saved["epoch"],
                                               "rooms": rooms, "inputs": "XYZRGB only"})


if __name__ == "__main__":
    main()
