"""Prepare local room arrays and both splits for the shared Area 5 encoder."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ditr_dgcnn.protocol import pretraining_sha256, sha256
from ditr_dgcnn.splits import CLASS_NAMES, validate_split


def match_room(source, destination, room_id, expected):
    metadata = json.loads((source / "metadata.json").read_text())
    if (metadata["source"]["room_id"] != room_id or metadata["num_points"] != expected["num_points"]
            or metadata.get("class_names", CLASS_NAMES) != CLASS_NAMES):
        raise ValueError(f"Room identity, point count or class order differs for {room_id}")
    destination.mkdir(parents=True)
    for name, expected_hash in expected["cache_sha256"].items():
        path = source / name
        local_hash = sha256(path)
        if local_hash != metadata["cache_sha256"][name]:
            raise ValueError(f"Source file differs from its metadata: {path}")
        output = destination / name
        if local_hash == expected_hash:
            output.symlink_to(path.resolve())
            continue
        # The same XYZ/RGB rows can be serialized in either C or Fortran order.
        if name not in ("xyz.npy", "rgb.npy"):
            raise ValueError(f"Source data differs from the release: {path}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        reordered = np.asfortranarray(array) if array.flags.c_contiguous else np.ascontiguousarray(array)
        np.save(output, reordered, allow_pickle=False)
        if sha256(output) != expected_hash:
            raise ValueError(f"Source data differs from the release: {path}")
    metadata["cache_sha256"] = expected["cache_sha256"]
    local_metadata = destination / "metadata.json"
    local_metadata.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
    return dict(expected, metadata_sha256=sha256(local_metadata))


def prepare(rooms, release):
    rooms, release = rooms.resolve(), release.resolve()
    if (rooms / "rooms").is_dir():
        rooms = rooms / "rooms"
    output = release / "local"
    if output.exists():
        raise FileExistsError(f"{output} already exists. Use the prepared splits or unpack a fresh copy to rebuild.")
    receipt = json.loads((release / "distill/pipeline-settings.json").read_text())
    splits = {}
    for budget in (25, 100):
        name = f"area5-label{budget}-subset0.json"
        split = json.loads((release / "splits" / name).read_text())
        if (pretraining_sha256(split) != receipt["pretraining_sha256"]
                or split["protocol"]["label_budget"] != {"percent": budget, "seed": 0}
                or split["protocol"]["test_area"] != 5):
            raise ValueError(f"Split differs from the shared encoder or label budget: {name}")
        splits[name] = split
    reference, other = splits.values()
    if reference["source_rooms"] != other["source_rooms"]:
        raise ValueError("The two splits reference different room arrays")
    with tempfile.TemporaryDirectory(dir=release, prefix=".prepare-") as tmp:
        stage = Path(tmp) / "local"
        records = {}
        for room, expected in reference["source_rooms"].items():
            records[room] = match_room(rooms / room, stage / "room_arrays" / room, room, expected)
        (stage / "splits").mkdir()
        for name, split in splits.items():
            split["source_rooms"] = records
            validate_split(split, require_class_names=True)
            (stage / "splits" / name).write_text(json.dumps(split, indent=2, sort_keys=True) + "\n")
        stage.rename(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rooms", type=Path, help="Prepared S3DIS room arrays")
    parser.add_argument("release", type=Path, help="Extracted encoder release directory")
    args = parser.parse_args()
    try:
        print(prepare(args.rooms, args.release))
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Could not prepare the shared splits: {error}\n")
