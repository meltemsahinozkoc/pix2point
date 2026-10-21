"""Fixed validation-block graph diagnostics; never a full-room baseline metric."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from baseline.common import nas_path, read_config, sha256, write_json
from baseline.data import (TRAIN_AREAS, CachedRooms, cache_room, evaluation_blocks,
                           manifest_path, rgb_noise_for_room)
from models.dgcnn import to_model_input
from models.graph_variants import DGCNNSegWithGraphPolicy, nonself_neighbor_jaccard

LAYERS = ("layer1", "layer2", "layer3")
SCOPE = "FIXED_VALIDATION_BLOCK_DIAGNOSTIC: selected full, nonpadded blocks; not full-room mIoU or a held-out test baseline"


def select_validation_rooms(manifest: dict, rooms_per_area: int) -> list[str]:
    """First sorted validation rooms per training Area; no outcome/label selection."""
    if rooms_per_area < 1:
        raise ValueError("rooms_per_area must be positive")
    splits = [manifest[key] for key in ("train_pool", "val", "test")]
    if any(len(values) != len(set(values)) for values in splits):
        raise ValueError("Duplicate rooms in split manifest")
    if any(set(splits[a]) & set(splits[b]) for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Split manifest contains room overlap")
    if any(room.split("/")[0] not in TRAIN_AREAS for room in splits[0] + splits[1]):
        raise ValueError("Training/validation must never include Area_5 or unknown Areas")
    if any(not room.startswith("Area_5/") for room in splits[2]):
        raise ValueError("Test split must contain Area_5 rooms only")
    selected = []
    for area in TRAIN_AREAS:
        choices = sorted(room for room in splits[1] if room.startswith(area + "/"))
        if not choices:
            raise ValueError(f"No validation rooms for {area}")
        selected.extend(choices[:rooms_per_area])
    return selected


def selected_full_blocks(room, num_points: int, block_size: float, limit: int):
    """Select by generator order only; omit padded or repeated-ID chunks."""
    if limit < 1:
        raise ValueError("blocks_per_room must be positive")
    selected = 0
    for ordinal, (features, labels, ids, mask) in enumerate(evaluation_blocks(room, num_points, block_size)):
        if not mask.all() or len(np.unique(ids)) != num_points:
            continue
        yield ordinal, features, labels, ids
        selected += 1
        if selected == limit:
            break


def semantic_edge_counts(labels: torch.Tensor, idx: torch.Tensor) -> dict:
    """Count nonself edges with equal ground-truth labels; labels are diagnostic only."""
    if labels.ndim != 2 or idx.ndim != 3 or labels.shape != idx.shape[:2]:
        raise ValueError("Expected labels (B,N) and indices (B,N,k)")
    query = torch.arange(labels.size(1), device=labels.device)[None, :, None]
    neighbor_labels = labels[torch.arange(labels.size(0), device=labels.device)[:, None, None], idx]
    valid = idx != query
    return {"same_label_edges": int(((neighbor_labels == labels.unsqueeze(-1)) & valid).sum()),
            "nonself_edges": int(valid.sum())}


def _git(*args):
    result = subprocess.run(["git", *args], cwd=REPO, text=True, capture_output=True)
    return result.stdout.strip() if result.returncode == 0 else "unavailable"


def _validate_checkpoint(saved: dict, config: dict, manifest: dict, manifest_sha: str):
    if saved.get("manifest_sha256") != manifest_sha:
        raise ValueError("Checkpoint manifest mismatch")
    ignored = {"output_dir", "device", "rgb_noise_std", "noise_seed", "clean_graph_replay"}
    if set(saved["config"]) != set(config):
        raise ValueError("Checkpoint/config fields differ")
    for key in config:
        if key not in ignored and config[key] != saved["config"][key]:
            raise ValueError(f"Checkpoint/config mismatch: {key}")
    for key in ("data_root", "kind", "split_seed", "val_fraction"):
        if manifest[key] != config[key]:
            raise ValueError(f"Config/manifest mismatch: {key}")
    if saved.get("kind") != config["kind"]:
        raise ValueError("Checkpoint kind mismatch")


def run_diagnostics(checkpoint: Path, config_path: Path, output: Path, device: str | None = None,
                    rooms_per_area: int = 2, blocks_per_room: int = 2,
                    noise_stds=(0., .05, .10, .20)) -> Path:
    output = output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Fresh output directory required: {output}")
    levels = list(noise_stds)
    if not levels or len(set(levels)) != len(levels) or any(not math.isfinite(s) or s < 0 for s in levels):
        raise ValueError("noise_stds must be unique, finite, nonnegative values")
    if blocks_per_room < 1:
        raise ValueError("blocks_per_room must be positive")
    config = read_config(config_path)
    manifest_file = manifest_path(config)
    manifest = json.loads(manifest_file.read_text())
    rooms = select_validation_rooms(manifest, rooms_per_area)
    target_device = torch.device(device or config["device"])
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    _validate_checkpoint(saved, config, manifest, sha256(manifest_file))
    model = DGCNNSegWithGraphPolicy(k=config["k"], emb_dims=config["emb_dims"], dropout=config["dropout"],
                                  graph_mode=config["graph_mode"], geometry_k=config["geometry_k"])
    model.load_state_dict(saved["model"], strict=True)
    model.to(target_device).eval()
    cache_root = nas_path(config["cache_root"])
    room_metadata = {}
    for room_id in rooms:
        metadata_file = cache_root / "rooms" / room_id / "metadata.json"
        if not metadata_file.is_file():
            raise FileNotFoundError(f"Prepare validation cache first: {metadata_file}")
        cache_room(nas_path(config["data_root"]), cache_root, room_id)  # verify existing source/cache hashes
        room_metadata[room_id] = {"metadata_sha256": sha256(metadata_file),
                                 "metadata": json.loads(metadata_file.read_text())}
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "run.json", {"status": "running", "scope": SCOPE, "kind": config["kind"]})
    try:
        shutil.copyfile(config_path, output / "config.json")
        shutil.copyfile(manifest_file, output / "manifest.json")
        sources = sorted((REPO / "src").rglob("*.py")) + [Path(__file__).resolve()]
        source_hashes = {}
        for source in sources:
            relative = source.relative_to(REPO)
            destination = output / "source_snapshot" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, destination)
            source_hashes[str(relative)] = sha256(source)
        provenance = {"scope": SCOPE, "kind": config["kind"], "checkpoint": str(checkpoint.resolve()),
                      "checkpoint_sha256": sha256(checkpoint), "checkpoint_epoch": saved.get("epoch"),
                      "manifest_sha256": sha256(manifest_file), "config_sha256": sha256(config_path),
                      "graph_mode": config["graph_mode"], "k": config["k"], "geometry_k": config["geometry_k"],
                      "num_points": config["num_points"], "block_size": config["block_size"],
                      "noise_stds": levels, "noise_seed": config["noise_seed"], "device": str(target_device),
                      "rooms_per_area": rooms_per_area, "blocks_per_room": blocks_per_room,
                      "selection": "First sorted val rooms per training Area; first full nonpadded shuffled evaluation blocks. No labels or model outcomes used in selection.",
                      "raw_point_index_definition": manifest["point_index_definition"], "rooms": rooms,
                      "room_metadata": room_metadata, "source_sha256": source_hashes,
                      "git_head": _git("rev-parse", "HEAD"), "git_status": _git("status", "--porcelain"),
                      "torch": str(torch.__version__), "numpy": np.__version__, "cuda": torch.version.cuda,
                      "oracle_note": "Clean-graph replay requires clean inputs and is a mechanism diagnostic, not a deployable method.",
                      "aggregation": "Jaccard averaged over nonempty nonself query unions; purity is matching nonself edges / all nonself edges; counts pooled across fixed blocks."}
        write_json(output / "provenance.json", provenance)
        accum = {(float(s), layer): dict(jaccard_sum=0., valid_queries=0, clean_same=0, clean_edges=0,
                                       noisy_same=0, noisy_edges=0, blocks=0) for s in levels for layer in LAYERS}
        accuracy = {float(s): dict(points=0, clean_correct=0, noisy_correct=0, oracle_correct=0) for s in levels}
        selection, cache = [], CachedRooms(cache_root)
        with torch.inference_mode():
            for room_id in rooms:
                room = cache.get(room_id)
                unit_noise = rgb_noise_for_room(room_id, len(room), config["noise_seed"])
                chosen = list(selected_full_blocks(room, config["num_points"], config["block_size"], blocks_per_room))
                selection.append({"room_id": room_id, "selected_blocks": len(chosen), "blocks": [
                    {"evaluation_block_ordinal": ordinal, "raw_point_indices": ids.tolist()}
                    for ordinal, _, _, ids in chosen]})
                for _, features, labels, ids in chosen:
                    clean_x = to_model_input(features).to(target_device)
                    y = torch.as_tensor(np.array(labels, copy=True), dtype=torch.long, device=target_device)[None]
                    clean_logits, clean_graphs = model.forward_with_graphs(clean_x)
                    for sigma in levels:
                        noisy_features = features.copy()
                        noisy_features[:, 3:] = np.clip(features[:, 3:] + sigma * unit_noise[ids], 0., 1.)
                        noisy_x = to_model_input(noisy_features).to(target_device)
                        noisy_logits, noisy_graphs = model.forward_with_graphs(noisy_x)
                        oracle_logits = clean_logits if sigma == 0 else model.forward_with_graphs(noisy_x, graphs=clean_graphs)[0]
                        invariant = LAYERS if config["graph_mode"] == "static_xyz" else ("layer1",)
                        if any(not torch.equal(clean_graphs[layer], noisy_graphs[layer]) for layer in invariant):
                            raise AssertionError("RGB-only corruption changed an XYZ-fixed graph")
                        a = accuracy[float(sigma)]
                        a["points"] += y.numel()
                        for name, logits in (("clean", clean_logits), ("noisy", noisy_logits), ("oracle", oracle_logits)):
                            a[name + "_correct"] += int((logits.argmax(1) == y).sum())
                        for layer in LAYERS:
                            jac = nonself_neighbor_jaccard(clean_graphs[layer], noisy_graphs[layer])
                            finite = torch.isfinite(jac)
                            clean_counts = semantic_edge_counts(y, clean_graphs[layer])
                            noisy_counts = semantic_edge_counts(y, noisy_graphs[layer])
                            row = accum[float(sigma), layer]
                            row["jaccard_sum"] += float(jac[finite].double().sum())
                            row["valid_queries"] += int(finite.sum())
                            row["clean_same"] += clean_counts["same_label_edges"]
                            row["clean_edges"] += clean_counts["nonself_edges"]
                            row["noisy_same"] += noisy_counts["same_label_edges"]
                            row["noisy_edges"] += noisy_counts["nonself_edges"]
                            row["blocks"] += 1
        if not any(row["blocks"] for row in accum.values()):
            raise ValueError("No full nonpadded blocks selected; reduce num_points using a matching checkpoint/config")
        rows = []
        for (sigma, layer), values in accum.items():
            a = accuracy[sigma]
            rows.append({"noise_std": sigma, "layer": layer, **values,
                         "neighbor_jaccard": values["jaccard_sum"] / values["valid_queries"] if values["valid_queries"] else None,
                         "clean_edge_purity": values["clean_same"] / values["clean_edges"] if values["clean_edges"] else None,
                         "noisy_edge_purity": values["noisy_same"] / values["noisy_edges"] if values["noisy_edges"] else None,
                         "sample_points": a["points"], **{
                             "diagnostic_" + name + "_accuracy": a[name + "_correct"] / a["points"] if a["points"] else None
                             for name in ("clean", "noisy", "oracle")}})
        write_json(output / "selected_points.json", selection)
        write_json(output / "summary.json", {"scope": SCOPE, "kind": config["kind"], "graph_mode": config["graph_mode"], "rows": rows})
        with (output / "summary.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        report = [SCOPE, "", "Policy: " + config["graph_mode"], "", provenance["oracle_note"], "",
                  "Semantic labels are used only to measure edge purity after fixed block selection.", "",
                  "| RGB sigma | Layer | Neighbor Jaccard | Clean edge purity | Noisy edge purity | Blocks |",
                  "|---|---|---|---|---|---|"]
        def fmt(value):
            return "undefined" if value is None else f"{value:.6f}"
        for row in rows:
            report.append(f"| {row['noise_std']} | {row['layer']} | {fmt(row['neighbor_jaccard'])} | {fmt(row['clean_edge_purity'])} | {fmt(row['noisy_edge_purity'])} | {row['blocks']} |")
        (output / "REPORT.md").write_text("\n".join(report) + "\n")
        write_json(output / "run.json", {"status": "complete", "scope": SCOPE, "kind": config["kind"],
                                         "selected_blocks": sum(s["selected_blocks"] for s in selection)})
        return output
    except Exception as exc:
        write_json(output / "run.json", {"status": "failed", "scope": SCOPE, "error": str(exc)})
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device")
    parser.add_argument("--rooms-per-area", type=int, default=2)
    parser.add_argument("--blocks-per-room", type=int, default=2)
    parser.add_argument("--noise-stds", type=float, nargs="+", default=[0., .05, .10, .20])
    args = parser.parse_args()
    print(run_diagnostics(args.checkpoint, args.config, args.output, args.device,
                          args.rooms_per_area, args.blocks_per_room, args.noise_stds))


if __name__ == "__main__":
    main()
