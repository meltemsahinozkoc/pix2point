"""Summarize completed robustness endpoints, paired by exact checkpoint SHA256."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


class IncompleteRun(Exception):
    """An incomplete or unsupported output is reported and omitted."""


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def load_endpoint(path: Path) -> dict:
    path = path.resolve()
    if not (path / "run.json").is_file():
        raise IncompleteRun("missing run.json")
    status = read_json(path / "run.json")
    if status.get("status") != "complete":
        raise IncompleteRun(f"status={status.get('status', 'unknown')}")
    config_path, manifest_path, provenance_path = [path / name for name in
                                                    ("config.json", "manifest.json", "provenance.json")]
    result_path = path / ("evaluation.json" if status.get("mode") == "eval" else "validation.json")
    if not all(p.is_file() for p in (config_path, manifest_path, provenance_path, result_path)):
        raise IncompleteRun("missing config/manifest/provenance/metrics")
    config, manifest, provenance, result = map(read_json, (config_path, manifest_path, provenance_path, result_path))
    required = {"kind", "graph_mode", "geometry_k", "seed", "label_fraction", "rgb_noise_std",
                "noise_seed", "clean_graph_replay", "num_points", "block_size"}
    if not required <= config.keys():
        raise IncompleteRun(f"unsupported config schema; missing {sorted(required - config.keys())}")
    kind = config["kind"]
    if kind not in {"REAL_SCRATCH", "SYNTHETIC_SMOKE"}:
        raise ValueError(f"{path}: unsupported result kind {kind}")
    if result.get("kind") != kind or manifest.get("kind") != kind or status.get("kind") != kind or provenance.get("kind") != kind:
        raise ValueError(f"{path}: mixed real/synthetic provenance")
    for key in ("graph_mode", "geometry_k", "rgb_noise_std", "noise_seed", "clean_graph_replay"):
        if result.get(key) != config[key]:
            raise ValueError(f"{path}: metric/config mismatch: {key}")
    sigma = float(config["rgb_noise_std"])
    score = float(result["mIoU"])
    if not math.isfinite(sigma) or sigma < 0 or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"{path}: invalid sigma/mIoU")
    if config["graph_mode"] not in {"dynamic", "geometry_limited", "static_xyz"}:
        raise ValueError(f"{path}: unknown graph mode")
    classes = result["class_names"]
    if classes != manifest["class_names"] or len(classes) != 13:
        raise ValueError(f"{path}: class schema mismatch")
    per_class = result["per_class"]
    if [c["name"] for c in per_class] != classes:
        raise ValueError(f"{path}: per-class schema mismatch")
    active = [float(c["iou"]) for c in per_class if c["iou"] is not None]
    if not active or any(not math.isfinite(v) or not 0 <= v <= 1 for v in active):
        raise ValueError(f"{path}: invalid per-class IoUs")
    if not math.isclose(statistics.mean(active), score, abs_tol=1e-9):
        raise ValueError(f"{path}: mIoU disagrees with per-class values")
    split = result.get("split", status.get("split", "val"))
    if split not in {"val", "test"}:
        raise ValueError(f"{path}: unsupported split {split}")
    coverage = {}
    for room in result["rooms"]:
        name = room["room_id"]
        if name in coverage or room["raw_points"] <= 0 or room["raw_points"] != room["covered_points"] or room["coverage"] != 1:
            raise ValueError(f"{path}: invalid or duplicate room coverage")
        coverage[name] = room["raw_points"]
    if set(coverage) != set(manifest[split]) or sum(coverage.values()) != result["counted_points"]:
        raise ValueError(f"{path}: evaluated room set or point counts disagree with manifest/coverage")
    confusion = result["confusion"]
    if len(confusion) != 13 or any(len(row) != 13 for row in confusion):
        raise ValueError(f"{path}: invalid confusion shape")
    if any(v < 0 or int(v) != v for row in confusion for v in row) or sum(map(sum, confusion)) != result["counted_points"]:
        raise ValueError(f"{path}: confusion count disagrees with coverage")
    metadata = {}
    for room_id in coverage:
        source = path / "cache_provenance" / room_id / "metadata.json"
        expected = provenance["room_metadata_sha256"].get(room_id)
        if not source.is_file() or file_sha(source) != expected:
            raise ValueError(f"{path}: cache provenance mismatch for {room_id}")
        metadata[room_id] = expected
    if provenance["manifest_sha256"] != file_sha(manifest_path):
        raise ValueError(f"{path}: manifest hash mismatch")
    if status.get("mode") == "eval":
        checkpoint = result["checkpoint_sha256"]
        original = Path(result["checkpoint"])
        if original.is_file() and file_sha(original) != checkpoint:
            raise ValueError(f"{path}: checkpoint bytes disagree with evaluation record")
    else:
        if not (path / "best.pt").is_file():
            raise IncompleteRun("missing best.pt")
        checkpoint = file_sha(path / "best.pt")
    if not isinstance(checkpoint, str) or len(checkpoint) != 64:
        raise ValueError(f"{path}: invalid checkpoint SHA256")
    # Output/device and eval-only corruption controls may differ for an exact
    # checkpoint. Architecture, training schedule, label budget and input settings may not.
    ignored = {"output_dir", "device", "rgb_noise_std", "noise_seed", "clean_graph_replay"}
    checkpoint_protocol = {k: v for k, v in config.items() if k not in ignored}
    seed_ignored = ignored | {"seed", "graph_mode", "geometry_k"}
    seed_protocol = {k: v for k, v in config.items() if k not in seed_ignored}
    data_signature = digest({"manifest": manifest, "coverage": coverage, "metadata": metadata,
                             "classes": classes, "point_policy": result["coverage_policy"]})
    return {"kind": kind, "split": split, "graph_mode": config["graph_mode"], "geometry_k": config["geometry_k"],
            "seed": config["seed"], "label_fraction": config["label_fraction"], "sigma": sigma,
            "noise_seed": config["noise_seed"], "clean_graph_replay": config["clean_graph_replay"],
            "row_class": "oracle_diagnostic" if config["clean_graph_replay"] else "normal",
            "mIoU": score, "miou_pct": 100 * score, "miou_class_count": len(active),
            "counted_points": result["counted_points"], "room_count": len(coverage), "coverage": 1.0,
            "checkpoint_sha256": checkpoint, "source_runs": [str(path)],
            "endpoint": result_path.name, "data_signature": data_signature,
            "checkpoint_protocol": digest(checkpoint_protocol),
            "seed_protocol": digest({"config": seed_protocol, "source": provenance.get("source_sha256", {})}),
            "manifest_id": digest(manifest)}


def collect(paths: list[Path]) -> tuple[list[dict], list[dict], list[str]]:
    endpoints, skipped, notes = [], [], []
    for path in sorted(set(p.resolve() for p in paths)):
        try:
            endpoints.append(load_endpoint(path))
        except IncompleteRun as exc:
            reason = str(exc)
            print(f"SKIP {path}: {reason}", file=sys.stderr)
            skipped.append({"path": str(path), "reason": reason})
    if not endpoints:
        raise ValueError("No compatible completed endpoints found")
    # Independent conditions must evaluate the same raw points and data schema.
    signatures = {}
    for row in endpoints:
        key = (row["kind"], row["split"], row["label_fraction"])
        previous = signatures.setdefault(key, (row["manifest_id"], row["data_signature"]))
        if previous != (row["manifest_id"], row["data_signature"]):
            raise ValueError(f"Mismatched evaluated raw-point counts/room sets/manifest/data schema for {key}")
    anchors = {}
    for row in endpoints:
        if row["sigma"] == 0 and not row["clean_graph_replay"]:
            key = (row["kind"], row["split"], row["checkpoint_sha256"])
            old = anchors.setdefault(key, row)
            if old["checkpoint_protocol"] != row["checkpoint_protocol"] or not math.isclose(old["mIoU"], row["mIoU"], abs_tol=1e-9):
                raise ValueError("Conflicting clean metrics/config for the same checkpoint")
    unique = {}
    for row in endpoints:
        anchor = anchors.get((row["kind"], row["split"], row["checkpoint_sha256"]))
        if anchor is None:
            raise ValueError(f"No clean endpoint for exact checkpoint {row['checkpoint_sha256']} ({row['source_runs'][0]})")
        if row["checkpoint_protocol"] != anchor["checkpoint_protocol"] or row["data_signature"] != anchor["data_signature"]:
            raise ValueError("Checkpoint pairing has mismatched config/label budget/data schema")
        row["clean_miou_pct"] = anchor["miou_pct"]
        row["clean_miou_class_count"] = anchor["miou_class_count"]
        row["delta_pp"] = row["miou_pct"] - anchor["miou_pct"]
        row["drop_pp"] = -row["delta_pp"]
        key = (row["kind"], row["split"], row["checkpoint_sha256"], row["sigma"],
               row["noise_seed"], row["clean_graph_replay"])
        if key in unique:
            old = unique[key]
            if not math.isclose(old["mIoU"], row["mIoU"], abs_tol=1e-9):
                raise ValueError("Conflicting repeated evaluation of the same condition/checkpoint")
            old["source_runs"].extend(row["source_runs"])
            notes.append(f"Merged identical endpoint for checkpoint {row['checkpoint_sha256'][:12]}, sigma={row['sigma']}")
        else:
            unique[key] = row
    rows = sorted(unique.values(), key=lambda r: (r["kind"], r["split"], r["label_fraction"], r["row_class"],
                                                  r["graph_mode"], r["seed"], r["sigma"], r["checkpoint_sha256"]))
    return rows, skipped, notes


def aggregate(rows: list[dict]) -> tuple[list[dict], list[str]]:
    groups, notes = {}, []
    for row in rows:
        key = tuple(row[k] for k in ("kind", "split", "label_fraction", "sigma", "noise_seed",
                                     "clean_graph_replay", "seed_protocol"))
        groups.setdefault(key, {}).setdefault((row["graph_mode"], row["geometry_k"]), []).append(row)
    summaries = []
    for methods in groups.values():
        seed_sets = [set(r["seed"] for r in values) for values in methods.values()]
        if any(seeds != seed_sets[0] for seeds in seed_sets):
            notes.append("Suppressed aggregate: graph policies have unmatched completed training-seed sets for this condition.")
            continue
        for values in methods.values():
            seeds = [r["seed"] for r in values]
            if len(seeds) != len(set(seeds)):
                notes.append("Suppressed aggregate: multiple independent checkpoints share one training seed.")
                continue
            if len(seeds) < 2:
                continue
            base = {k: values[0][k] for k in ("kind", "split", "label_fraction", "graph_mode", "geometry_k",
                                            "sigma", "noise_seed", "clean_graph_replay", "row_class")}
            base.update(training_seeds=sorted(seeds), n_training_seeds=len(seeds))
            for field in ("miou_pct", "clean_miou_pct", "delta_pp", "drop_pp"):
                base[field + "_mean"] = statistics.mean(r[field] for r in values)
                base[field + "_std"] = statistics.stdev(r[field] for r in values)
            summaries.append(base)
    return summaries, notes


COLUMNS = ["kind", "split", "row_class", "graph_mode", "geometry_k", "seed", "label_fraction",
           "sigma", "noise_seed", "clean_graph_replay", "checkpoint_sha256", "clean_miou_pct", "miou_pct", "delta_pp", "drop_pp",
           "clean_miou_class_count", "miou_class_count", "counted_points", "room_count", "coverage", "source_runs"]


def write_report(output: Path, rows: list[dict], skipped: list[dict], aggregates: list[dict], notes: list[str]) -> None:
    output.mkdir(parents=True, exist_ok=False)
    payload = {"rows": rows, "aggregates": aggregates, "skipped": skipped, "notes": notes,
               "units": "mIoU values are 0..1; *_pct values are percent; delta_pp=noisy-clean, drop_pp=clean-noisy",
               "oracle_policy": "clean-graph replay requires clean inputs and is an oracle diagnostic, not deployment",
               "uncertainty_policy": "Sample standard deviation only across >=2 matched distinct training seeds; no confidence claims"}
    (output / "summary.json").write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    with (output / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "source_runs": ";".join(row["source_runs"])})
    lines = ["# Completed robustness endpoints", "",
             "mIoU is shown in %. Delta is noisy minus clean in percentage points. Each row uses the exact same checkpoint as its clean anchor.",
             "Oracle rows require clean inputs and are diagnostics, not deployable methods. Single training seeds support no uncertainty claim.", ""]
    for kind in sorted({r["kind"] for r in rows}):
        for category in ("normal", "oracle_diagnostic"):
            selected = [r for r in rows if r["kind"] == kind and r["row_class"] == category]
            if not selected:
                continue
            lines += [f"## {kind} / {category}", "",
                      "| Split | Graph | Labels | Seed | Noise seed | Sigma | Clean mIoU | mIoU | Delta pp | IoU classes | Points | Checkpoint |",
                      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
            for r in selected:
                lines.append(f"| {r['split']} | {r['graph_mode']} | {r['label_fraction']:.0%} | {r['seed']} | {r['noise_seed']} | {r['sigma']:g} | {r['clean_miou_pct']:.3f} | {r['miou_pct']:.3f} | {r['delta_pp']:+.3f} | {r['miou_class_count']} | {r['counted_points']} | {r['checkpoint_sha256'][:12]} |")
            lines.append("")
    if aggregates:
        lines += ["## Matched training-seed summaries", "", "Mean ± sample standard deviation across the listed training seeds; these are not confidence intervals.", "",
                  "| Kind | Split | Labels | Graph | Oracle | Sigma | Noise seed | Training seeds | mIoU % | Delta pp |",
                  "|---|---|---:|---|---|---:|---:|---|---:|---:|"]
        for r in aggregates:
            lines.append(f"| {r['kind']} | {r['split']} | {r['label_fraction']:.0%} | {r['graph_mode']} | {r['clean_graph_replay']} | {r['sigma']:g} | {r['noise_seed']} | {r['training_seeds']} | {r['miou_pct_mean']:.3f} ± {r['miou_pct_std']:.3f} | {r['delta_pp_mean']:+.3f} ± {r['delta_pp_std']:.3f} |")
        lines.append("")
    if skipped or notes:
        lines += ["## Excluded or qualified outputs", ""]
        lines += [f"- SKIP {r['path']}: {r['reason']}" for r in skipped]
        lines += [f"- {note}" for note in sorted(set(notes))]
    (output / "summary.md").write_text("\n".join(lines) + "\n")


def plot_figures(output: Path, rows: list[dict]) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("SKIP figures: matplotlib unavailable", file=sys.stderr)
        return []
    figures = []
    groups = {}
    for row in rows:
        key = (row["kind"], row["split"], row["label_fraction"])
        groups.setdefault(key, []).append(row)
    for i, (key, values) in enumerate(sorted(groups.items())):
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        curves = {}
        for row in values:
            curve = (row["graph_mode"], row["seed"], row["checkpoint_sha256"], row["clean_graph_replay"], row["noise_seed"])
            curves.setdefault(curve, []).append(row)
        for (graph, seed, checkpoint, replay, noise_seed), curve in sorted(curves.items()):
            curve.sort(key=lambda r: r["sigma"])
            x = [r["sigma"] for r in curve]
            label = f"{graph}, seed {seed}, noise {noise_seed}, {checkpoint[:7]}" + (" oracle" if replay else "")
            for ax, field in zip(axes, ("miou_pct", "delta_pp")):
                ax.plot(x, [r[field] for r in curve], marker="o", linestyle="--" if replay else "-", label=label)
        axes[0].set_ylabel("mIoU (%)")
        axes[1].set_ylabel("Noisy - clean mIoU (pp)")
        for ax in axes:
            ax.set_xlabel("RGB Gaussian sigma on [0,1]")
            ax.grid(alpha=.25)
        axes[0].legend(fontsize=7)
        fig.suptitle(f"{key[0]} / {key[1]} / {key[2]:.0%} room labels")
        fig.tight_layout()
        name = f"{key[0].lower()}_{key[1]}_{i}_robustness.png"
        fig.savefig(output / name, dpi=150)
        plt.close(fig)
        figures.append(name)
    training = {}
    for row in rows:
        for run in row["source_runs"]:
            path = Path(run) / "epochs.jsonl"
            if path.is_file():
                training[str(path)] = row
    if training:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for path, row in sorted(training.items()):
            records = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
            label = f"{row['kind']} {row['graph_mode']} seed {row['seed']}"
            axes[0].plot([r["epoch"] for r in records], [r["train_loss"] for r in records], label=label)
            axes[1].plot([r["epoch"] for r in records], [100*r["val_mIoU"] for r in records], label=label)
        axes[0].set_ylabel("Training cross-entropy")
        axes[1].set_ylabel("Validation mIoU (%)")
        for ax in axes:
            ax.set_xlabel("Epoch")
            ax.grid(alpha=.25)
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        name = "training_curves.png"
        fig.savefig(output / name, dpi=150)
        plt.close(fig)
        figures.append(name)
    return figures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--runs", nargs="+", type=Path)
    source.add_argument("--root", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory; existing paths refused")
    parser.add_argument("--figures", action="store_true")
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error("output exists; choose a fresh directory")
    paths = args.runs if args.runs else [p.parent for p in args.root.rglob("run.json")]
    try:
        rows, skipped, notes = collect(paths)
        aggregates, warnings = aggregate(rows)
        write_report(args.output, rows, skipped, aggregates, notes + warnings)
        if args.figures:
            plot_figures(args.output, rows)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(args.output.resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
