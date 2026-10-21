"""Strict matched-seed figures from summarize_robustness.py summary.json.

Normal figures require 25% room labels, validation, noise_seed=0, all three
policies and all requested seeds at sigma 0/.05/.10/.20. Oracle figures require
explicit dynamic clean-graph replay endpoints at --oracle-noise-stds (default
primary sigma .10), paired by exact checkpoint SHA256, severity and seed.
No training/checkpoint evaluation is performed. Existing outputs are refused.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics

POLICIES = ("dynamic", "geometry_limited", "static_xyz")
SIGMAS = (0., .05, .10, .20)
PRIMARY_SIGMA = .10
COLORS = {"dynamic": "#0072B2", "geometry_limited": "#009E73", "static_xyz": "#D55E00"}
MARKERS = {"dynamic": "o", "geometry_limited": "s", "static_xyz": "^"}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value, name):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"Invalid SHA256/digest field: {name}")
    return value


def validate_row(row):
    for key in ("checkpoint_sha256", "data_signature", "manifest_id", "checkpoint_protocol", "seed_protocol"):
        fingerprint(row[key], key)
    for key in ("miou_pct", "clean_miou_pct", "drop_pp"):
        if not isinstance(row[key], (int, float)) or not math.isfinite(row[key]):
            raise ValueError(f"Invalid finite metric {key}")
    if not 0 <= row["miou_pct"] <= 100 or not 0 <= row["clean_miou_pct"] <= 100:
        raise ValueError("mIoU percent must lie in [0,100]")
    if not math.isclose(row["drop_pp"], row["clean_miou_pct"] - row["miou_pct"], abs_tol=1e-8):
        raise ValueError("Reported drop_pp does not equal clean minus noisy mIoU")
    if row["coverage"] != 1 or row["counted_points"] <= 0 or row["room_count"] <= 0:
        raise ValueError("Only complete full-room validation endpoints may be plotted")
    if not isinstance(row["clean_graph_replay"], bool):
        raise ValueError("clean_graph_replay must be boolean")
    expected = "oracle_diagnostic" if row["clean_graph_replay"] else "normal"
    if row["row_class"] != expected:
        raise ValueError("Contradictory endpoint row_class/replay flag")


def grouped_point(sigma, values, seeds):
    return {"sigma": sigma, "training_seeds": seeds, "values": values,
            "n": len(values), "mean": statistics.mean(values),
            "sample_std": statistics.stdev(values) if len(values) >= 2 else None}


def collect_values(payload, seeds, oracle_sigmas, fixture_smoke=False):
    """Fail closed on missing endpoints, duplicate conditions or mismatched data."""
    kind = "SYNTHETIC_SMOKE" if fixture_smoke else "REAL_SCRATCH"
    normal, oracle, excluded = {}, {}, Counter()
    rows = payload["rows"]
    for row in rows:
        if row.get("kind") != kind:
            excluded["other_kind"] += 1
            continue
        if row.get("split") != "val" or row.get("label_fraction") != .25 or row.get("noise_seed") != 0:
            excluded["other_split_label_budget_or_noise_seed"] += 1
            continue
        if row.get("seed") not in seeds or row.get("graph_mode") not in POLICIES:
            excluded["other_training_seed_or_policy"] += 1
            continue
        replay = row.get("clean_graph_replay")
        sigma = row.get("sigma")
        if replay is False and sigma in SIGMAS:
            destination, key = normal, (row["graph_mode"], row["seed"], float(sigma))
        elif replay is True and row["graph_mode"] == "dynamic" and sigma in oracle_sigmas:
            destination, key = oracle, (row["seed"], float(sigma))
        else:
            excluded["other_replay_condition_or_severity"] += 1
            continue
        validate_row(row)
        if key in destination:
            raise ValueError(f"Duplicate requested endpoint: {key}")
        destination[key] = row
    missing = [(p, seed, s) for p in POLICIES for seed in seeds for s in SIGMAS if (p, seed, s) not in normal]
    if missing:
        raise ValueError(f"Missing normal policy/seed/severity endpoints: {missing}")
    missing_oracle = [(seed, s) for seed in seeds for s in oracle_sigmas if (seed, s) not in oracle]
    if missing_oracle:
        raise ValueError(f"Missing explicit dynamic oracle endpoints: {missing_oracle}")
    selected = list(normal.values()) + list(oracle.values())
    for field in ("kind", "split", "label_fraction", "noise_seed", "seed_protocol", "manifest_id", "data_signature", "counted_points", "room_count"):
        if len({row[field] for row in selected}) != 1:
            raise ValueError(f"Requested endpoints have mismatched {field}")
    geometry = {}
    for policy in POLICIES:
        policy_rows = [row for row in normal.values() if row["graph_mode"] == policy]
        if len({row["geometry_k"] for row in policy_rows}) != 1:
            raise ValueError(f"geometry_k changes across requested seeds/severities: {policy}")
        geometry[policy] = policy_rows[0]["geometry_k"]
        checkpoint_by_seed = []
        for seed in seeds:
            anchor = normal[policy, seed, 0.]
            checkpoint_by_seed.append(anchor["checkpoint_sha256"])
            for sigma in SIGMAS:
                row = normal[policy, seed, sigma]
                if row["checkpoint_sha256"] != anchor["checkpoint_sha256"] or row["checkpoint_protocol"] != anchor["checkpoint_protocol"]:
                    raise ValueError(f"Clean/noisy checkpoint pairing mismatch: {policy}, seed {seed}")
                if not math.isclose(row["clean_miou_pct"], anchor["miou_pct"], abs_tol=1e-8):
                    raise ValueError("Clean anchor metric mismatch")
        if len(set(checkpoint_by_seed)) != len(seeds):
            raise ValueError(f"Distinct training seeds reuse an identical checkpoint: {policy}")
    curves = {metric: {} for metric in ("miou_pct", "drop_pp")}
    for metric in curves:
        for policy in POLICIES:
            curves[metric][policy] = [grouped_point(sigma, [normal[policy, seed, sigma][metric] for seed in seeds], seeds)
                                      for sigma in SIGMAS]
    oracle_gains = []
    oracle_pairs = []
    for sigma in oracle_sigmas:
        gains = []
        for seed in seeds:
            base, replay = normal["dynamic", seed, sigma], oracle[seed, sigma]
            for field in ("checkpoint_sha256", "checkpoint_protocol", "clean_miou_pct", "geometry_k"):
                if base[field] != replay[field]:
                    raise ValueError(f"Oracle/normal pairing mismatch: {field}, seed {seed}, sigma {sigma}")
            gain = replay["miou_pct"] - base["miou_pct"]
            gains.append(gain)
            oracle_pairs.append({"seed": seed, "sigma": sigma, "checkpoint_sha256": base["checkpoint_sha256"],
                                 "normal_miou_pct": base["miou_pct"], "oracle_miou_pct": replay["miou_pct"],
                                 "replay_gain_pp": gain, "normal_source_runs": base["source_runs"],
                                 "oracle_source_runs": replay["source_runs"]})
        oracle_gains.append(grouped_point(sigma, gains, seeds))
    return {"kind": kind, "fixture_smoke": fixture_smoke, "split": "val", "label_fraction": .25,
            "noise_seed": 0, "training_seeds": seeds, "n_training_seeds": len(seeds),
            "normal_sigmas": list(SIGMAS), "primary_sigma": PRIMARY_SIGMA,
            "oracle_sigmas": oracle_sigmas, "geometry_k_by_policy": geometry,
            "uncertainty": "Sample standard deviation across matched training seeds, ddof=1; not confidence intervals. n=1 has no variability estimate.",
            "drop_definition": "Clean minus noisy mIoU, in percentage points, paired within each training checkpoint before aggregation.",
            "oracle_definition": "Dynamic oracle clean-graph replay minus normal evaluation, paired by exact checkpoint SHA256, seed and severity. Requires clean inputs; not deployable.",
            "curves": curves, "oracle_gain_pp": oracle_gains, "oracle_pairs": oracle_pairs,
            "selected_endpoint_rows": selected, "excluded_row_counts": dict(excluded),
            "input_row_count": len(rows)}


def json_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def collect_graph_diagnostics(paths, data):
    """Validate and pair fixed-block diagnostics without touching model weights."""
    seeds, kind = data["training_seeds"], data["kind"]
    anchors = {(r["graph_mode"], r["seed"]): r for r in data["selected_endpoint_rows"]
               if not r["clean_graph_replay"] and r["sigma"] == PRIMARY_SIGMA}
    matched, excluded, shared_selection = {}, [], None
    paths = [Path(p).expanduser().resolve() for p in paths]
    if len(paths) != len(set(paths)):
        raise ValueError("Duplicate diagnostic directories supplied")
    filenames = ("run.json", "config.json", "manifest.json", "provenance.json", "summary.json", "selected_points.json")
    for directory in paths:
        raw = {name: (directory / name).read_bytes() for name in filenames}
        records = {name: json.loads(value) for name, value in raw.items()}
        hashes = {name: hashlib.sha256(value).hexdigest() for name, value in raw.items()}
        status, config, manifest, provenance, summary, selection = [records[name] for name in filenames]
        if status.get("status") != "complete":
            raise ValueError(f"Incomplete diagnostic: {directory}")
        if len({r.get("kind") for r in (status, config, manifest, provenance, summary)}) != 1:
            raise ValueError(f"Mixed diagnostic kind/provenance: {directory}")
        for name in ("config", "manifest"):
            if provenance[name + "_sha256"] != hashes[name + ".json"]:
                raise ValueError(f"Diagnostic {name} SHA mismatch: {directory}")
        scopes = [r.get("scope", "") for r in (status, provenance, summary)]
        if len(set(scopes)) != 1 or not scopes[0].startswith("FIXED_VALIDATION_BLOCK_DIAGNOSTIC"):
            raise ValueError("Diagnostic scope must explicitly identify fixed validation blocks")
        excluded_record = {"directory": str(directory), "input_sha256": hashes}
        if config["label_fraction"] != .25:
            excluded.append({**excluded_record, "reason": "100%-label control or other label budget excluded"})
            continue
        if config["kind"] != kind or config["seed"] not in seeds or config["graph_mode"] not in POLICIES:
            excluded.append({**excluded_record, "reason": "unrequested kind, training seed or graph policy"})
            continue
        key = config["graph_mode"], config["seed"]
        if key in matched:
            raise ValueError(f"Duplicate graph diagnostic policy/seed: {key}")
        anchor = anchors[key]
        if config["noise_seed"] != 0 or provenance["noise_seed"] != 0 or config["clean_graph_replay"]:
            raise ValueError("Graph diagnostics require noise_seed=0 and normal graph policy config")
        for field in ("graph_mode", "geometry_k", "k", "num_points", "block_size"):
            if provenance[field] != config[field]:
                raise ValueError(f"Diagnostic config/provenance mismatch: {field}")
        if summary["graph_mode"] != config["graph_mode"] or provenance["checkpoint_sha256"] != anchor["checkpoint_sha256"]:
            raise ValueError("Diagnostic checkpoint/graph policy does not match the main summary")
        if json_digest(manifest) != anchor["manifest_id"]:
            raise ValueError("Diagnostic manifest differs from the main summary")
        normalized = dict(config)
        for field in ("data_root", "cache_root"):
            normalized[field] = str(Path(config[field]).expanduser().resolve())
        ignored = {"output_dir", "device", "rgb_noise_std", "noise_seed", "clean_graph_replay"}
        if json_digest({k: v for k, v in normalized.items() if k not in ignored}) != anchor["checkpoint_protocol"]:
            raise ValueError("Diagnostic training seed/model/config protocol differs from the main checkpoint")
        checkpoint = Path(provenance["checkpoint"])
        if checkpoint.is_file() and sha256(checkpoint) != anchor["checkpoint_sha256"]:
            raise ValueError("Diagnostic checkpoint bytes changed")
        main_directory = next((Path(p) for p in anchor["source_runs"] if (Path(p) / "provenance.json").is_file()), None)
        if main_directory is None:
            raise ValueError("Main endpoint provenance files are required to validate diagnostic source/cache identity")
        main_file = main_directory / "provenance.json"
        main_provenance = json.loads(main_file.read_bytes())
        if main_provenance["manifest_sha256"] != provenance["manifest_sha256"] or main_provenance["kind"] != kind:
            raise ValueError("Diagnostic/main manifest SHA or kind mismatch")
        model_source = {k: v for k, v in main_provenance["source_sha256"].items() if k.startswith("src/")}
        if not model_source or any(provenance["source_sha256"].get(k) != v for k, v in model_source.items()):
            raise ValueError("Diagnostic and main endpoint model/data source hashes differ")
        for relative, expected in provenance["source_sha256"].items():
            relative = Path(relative)
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Invalid diagnostic source snapshot path")
            if sha256(directory / "source_snapshot" / relative) != expected:
                raise ValueError("Diagnostic source snapshot SHA mismatch")
        if [r["room_id"] for r in selection] != provenance["rooms"] or len(selection) != len({r["room_id"] for r in selection}):
            raise ValueError("Diagnostic selected room list/provenance mismatch")
        blocks, points, used_rooms = 0, 0, 0
        for room in selection:
            room_id = room["room_id"]
            if room_id not in manifest["val"] or room_id.startswith("Area_5/"):
                raise ValueError("Graph diagnostic selection must contain validation rooms only, never Area_5")
            embedded = provenance["room_metadata"][room_id]
            expected = main_provenance["room_metadata_sha256"][room_id]
            metadata_path = main_directory / "cache_provenance" / room_id / "metadata.json"
            if embedded["metadata_sha256"] != expected or sha256(metadata_path) != expected:
                raise ValueError("Diagnostic/main cached point metadata SHA mismatch")
            if embedded["metadata"] != json.loads(metadata_path.read_bytes()):
                raise ValueError("Diagnostic embedded point metadata differs from main endpoint")
            if room["selected_blocks"] != len(room["blocks"]):
                raise ValueError("Diagnostic block selection count mismatch")
            seen, ordinals = set(), set()
            for block in room["blocks"]:
                ids, ordinal = block["raw_point_indices"], block["evaluation_block_ordinal"]
                if (len(ids) != config["num_points"] or len(set(ids)) != len(ids) or
                    any(type(i) is not int or not 0 <= i < embedded["metadata"]["num_points"] for i in ids) or
                    seen.intersection(ids) or type(ordinal) is not int or ordinal < 0 or ordinal in ordinals):
                    raise ValueError("Graph diagnostic raw IDs must form full, unique, nonpadded blocks")
                seen.update(ids)
                ordinals.add(ordinal)
                points += len(ids)
                blocks += 1
            used_rooms += bool(room["blocks"])
        if blocks <= 0 or status["selected_blocks"] != blocks:
            raise ValueError("No graph blocks selected or run block count mismatch")
        identity = json_digest(selection)
        if shared_selection is None:
            shared_selection = selection
        elif json_digest(shared_selection) != identity:
            raise ValueError("Graph diagnostics use different selected raw point IDs/blocks across policies or seeds")
        primary = {}
        fields = ("jaccard_sum", "valid_queries", "clean_same", "clean_edges", "noisy_same", "noisy_edges",
                  "blocks", "sample_points", "neighbor_jaccard", "clean_edge_purity", "noisy_edge_purity")
        for row in summary["rows"]:
            invariant = row["layer"] == "layer1" or config["graph_mode"] == "static_xyz"
            if invariant and (row["neighbor_jaccard"] is None or not math.isclose(row["neighbor_jaccard"], 1., abs_tol=1e-8)):
                raise ValueError("XYZ-fixed graph must have nonself neighbor Jaccard=1")
            if invariant and not math.isclose(row["clean_edge_purity"], row["noisy_edge_purity"], abs_tol=1e-8):
                raise ValueError("An unchanged graph cannot change semantic edge purity")
            if row["noise_std"] != PRIMARY_SIGMA:
                continue
            layer = row["layer"]
            if layer not in ("layer1", "layer2", "layer3") or layer in primary:
                raise ValueError("Invalid or duplicate primary graph layer")
            if row["sample_points"] != points or row["blocks"] != blocks or row["valid_queries"] != points:
                raise ValueError("Diagnostic graph point/query/block counts disagree with fixed selection")
            for name in ("valid_queries", "clean_same", "clean_edges", "noisy_same", "noisy_edges", "blocks", "sample_points"):
                if type(row[name]) is not int or row[name] < 0:
                    raise ValueError("Graph diagnostic counts must be nonnegative integers")
            if not math.isfinite(row["jaccard_sum"]) or not 0 <= row["jaccard_sum"] <= points:
                raise ValueError("Invalid diagnostic Jaccard sum")
            if not math.isclose(row["neighbor_jaccard"], row["jaccard_sum"] / points, abs_tol=1e-8):
                raise ValueError("Diagnostic Jaccard mean/count mismatch")
            for condition in ("clean", "noisy"):
                same, edges = row[condition + "_same"], row[condition + "_edges"]
                if not 0 <= same <= edges <= points * config["k"] or edges == 0:
                    raise ValueError("Invalid semantic edge counts")
                if not math.isclose(row[condition + "_edge_purity"], same / edges, abs_tol=1e-8):
                    raise ValueError("Diagnostic edge purity/count mismatch")
            primary[layer] = {name: row[name] for name in fields}
            primary[layer]["purity_drop_pp"] = 100 * (row["clean_edge_purity"] - row["noisy_edge_purity"])
        if set(primary) != {"layer1", "layer2", "layer3"} or PRIMARY_SIGMA not in provenance["noise_stds"]:
            raise ValueError("Missing primary graph diagnostic severity/layers")
        matched[key] = {"directory": str(directory), "graph_mode": key[0], "seed": key[1],
                        "checkpoint_sha256": anchor["checkpoint_sha256"], "input_sha256": hashes,
                        "main_endpoint_directory": str(main_directory), "main_provenance_sha256": sha256(main_file),
                        "selection_identity": identity, "sample_points": points, "blocks": blocks,
                        "rooms_with_selected_blocks": used_rooms, "primary_layers": primary}
    missing = [(p, seed) for p in POLICIES for seed in seeds if (p, seed) not in matched]
    if missing:
        raise ValueError(f"Missing requested graph diagnostics: {missing}")
    per_seed = [matched[p, seed] for p in POLICIES for seed in seeds]
    metrics = ("neighbor_jaccard", "clean_edge_purity", "noisy_edge_purity", "purity_drop_pp")
    grouped = {metric: {p: [{**grouped_point(PRIMARY_SIGMA, [matched[p, seed]["primary_layers"][layer][metric] for seed in seeds], seeds), "layer": layer}
                           for layer in ("layer2", "layer3")] for p in POLICIES} for metric in metrics}
    return {"scope": "Fixed validation-block diagnostic; NOT full-room mIoU", "sigma": PRIMARY_SIGMA,
            "noise_seed": 0, "training_seeds": seeds, "sample_points_per_checkpoint": per_seed[0]["sample_points"],
            "blocks_per_checkpoint": per_seed[0]["blocks"], "rooms_with_selected_blocks": per_seed[0]["rooms_with_selected_blocks"],
            "shared_selected_points": shared_selection, "per_seed": per_seed, "grouped": grouped,
            "excluded_diagnostics": excluded, "accuracy_policy": "Sample accuracy fields are intentionally neither read nor aggregated.",
            "interpretation": "Semantic edge purity is descriptive; higher purity does not establish better segmentation quality.",
            "units": "Jaccard and absolute purity are fractions; purity_drop_pp is 100*(clean purity-noisy purity)."}


def render_figures(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "legend.fontsize": 9, "pdf.fonttype": 42,
                         "ps.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
    seeds, n = data["training_seeds"], data["n_training_seeds"]
    variability = f"Mean ± sample SD (n={n}); bands/error bars are not confidence intervals." if n >= 2 else "Single training seed (n=1); variability is not estimated."
    caption = "Training seeds: " + ", ".join(map(str, seeds)) + ". " + variability
    prefix = "fixture_" if data["fixture_smoke"] else ""
    labels = {"dynamic": "Dynamic", "geometry_limited": f"Geometry-limited ({data['geometry_k_by_policy']['geometry_limited']} candidates)", "static_xyz": "Static XYZ"}

    def decorate(ax, sigmas):
        ax.set_xlabel("RGB Gaussian noise σ (colors in [0, 1])")
        ax.set_xticks(sigmas, [f"{s:.2f}" for s in sigmas])
        ax.grid(axis="y", color="#d9d9d9", linewidth=.65, alpha=.8)
        ax.set_axisbelow(True)
        ax.axvline(PRIMARY_SIGMA, linestyle=(0, (4, 3)), color="#777777", linewidth=1.1, zorder=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))

    def save(fig, stem):
        if data["fixture_smoke"]:
            fig.text(.5, .51, "SYNTHETIC FIXTURE — NOT EXPERIMENT RESULTS", ha="center", va="center",
                     fontsize=14, color="#b00020", alpha=.85, rotation=12)
        names = []
        for extension in ("pdf", "png"):
            name = prefix + stem + "." + extension
            fig.savefig(output / name, dpi=300, bbox_inches="tight", facecolor="white")
            names.append(name)
        plt.close(fig)
        return names

    fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.6))
    for ax, metric, ylabel in zip(axes, ("miou_pct", "drop_pp"), ("Validation mIoU (%)", "Clean − noisy mIoU (pp)")):
        for policy in POLICIES:
            values = data["curves"][metric][policy]
            x, y = [p["sigma"] for p in values], [p["mean"] for p in values]
            ax.plot(x, y, color=COLORS[policy], marker=MARKERS[policy], linewidth=2, markersize=5, label=labels[policy])
            if n >= 2:
                lower = [p["mean"] - p["sample_std"] for p in values]
                upper = [p["mean"] + p["sample_std"] for p in values]
                ax.fill_between(x, lower, upper, color=COLORS[policy], alpha=.14, linewidth=0)
        decorate(ax, SIGMAS)
        ax.set_ylabel(ylabel)
        if metric == "drop_pp":
            ax.axhline(0, color="#777777", linewidth=.8)
    axes[0].legend(loc="best", frameon=False)
    axes[0].set_title("Segmentation performance")
    axes[1].set_title("Degradation from each checkpoint's clean score")
    fig.suptitle("25% labeled training rooms · validation · corruption seed 0", y=1.00, fontsize=12)
    fig.text(.5, .015, caption + "\nDashed line: prespecified primary severity σ = 0.10.", ha="center", fontsize=8.5)
    fig.tight_layout(rect=(0, .105, 1, .95))
    names = save(fig, "matched_seed_robustness")

    fig, ax = plt.subplots(figsize=(6.3, 4.6))
    points = data["oracle_gain_pp"]
    x, y = [p["sigma"] for p in points], [p["mean"] for p in points]
    errors = [p["sample_std"] for p in points] if n >= 2 else None
    ax.errorbar(x, y, yerr=errors, color=COLORS["dynamic"], marker="D", markersize=6,
                linewidth=1.7, elinewidth=1.4, capsize=4, label="Paired oracle replay gain")
    decorate(ax, data["oracle_sigmas"])
    if len(x) == 1:
        ax.set_xlim(max(-.01, x[0] - .06), x[0] + .06)
    ax.axhline(0, color="#555555", linewidth=.8)
    ax.set_ylabel("Oracle replay − normal mIoU (pp)")
    ax.set_title("Dynamic graph: clean-graph replay diagnostic")
    oracle_caption = "Training seeds: " + ", ".join(map(str, seeds)) + f" (n={n})."
    oracle_caption += "\nMean ± sample SD; error bars are not confidence intervals." if n >= 2 else "\nSingle training seed; variability is not estimated."
    oracle_caption += "\nOracle requires clean inputs; not a deployable method. Primary σ = 0.10."
    fig.text(.5, .015, oracle_caption, ha="center", va="bottom", fontsize=8)
    fig.tight_layout(rect=(0, .12, 1, 1))
    names += save(fig, "dynamic_oracle_replay_gain")
    if "graph_diagnostics" in data:
        graph = data["graph_diagnostics"]
        fig, axes = plt.subplots(1, 2, figsize=(11.7, 4.8))
        for ax, metric, ylabel in zip(axes, ("neighbor_jaccard", "purity_drop_pp"),
                                     ("Nonself neighbor Jaccard", "Clean − noisy semantic edge purity (pp)")):
            for policy in POLICIES:
                values = graph["grouped"][metric][policy]
                ax.errorbar([0, 1], [p["mean"] for p in values],
                            yerr=[p["sample_std"] for p in values] if n >= 2 else None,
                            color=COLORS[policy], marker=MARKERS[policy], markersize=5,
                            linewidth=1.8, capsize=4, label=labels[policy])
            ax.set_xticks([0, 1], ["EdgeConv 2", "EdgeConv 3"])
            ax.set_xlim(-.13, 1.13)
            ax.set_ylabel(ylabel)
            ax.grid(axis="y", color="#d9d9d9", linewidth=.65, alpha=.8)
            ax.set_axisbelow(True)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        axes[0].set_ylim(-.03, 1.03)
        axes[0].set_title("Clean/noisy graph overlap")
        axes[1].set_title("Descriptive change in semantic edge purity")
        axes[1].axhline(0, color="#777777", linewidth=.8)
        axes[0].legend(loc="best", frameon=False)
        fig.suptitle("Fixed validation-block diagnostic · primary σ = 0.10 · 25% labeled rooms", y=1., fontsize=12)
        graph_caption = (f"Same {graph['sample_points_per_checkpoint']:,} unique raw points in {graph['blocks_per_checkpoint']} full blocks "
                         f"from {graph['rooms_with_selected_blocks']} validation rooms per checkpoint; noise seed 0.\n" + caption +
                         "\nNot a full-room metric. Edge purity does not establish segmentation quality.")
        fig.text(.5, .01, graph_caption, ha="center", va="bottom", fontsize=8)
        fig.tight_layout(rect=(0, .17, 1, .95))
        names += save(fig, "fixed_validation_block_graph_diagnostics")
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Fresh directory, never overwritten")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Default: 0 1 2. n=1 must be explicit.")
    parser.add_argument("--oracle-noise-stds", type=float, nargs="+", default=[.10],
                        help="Require explicit replay rows at these severities (default primary .10)")
    parser.add_argument("--diagnostics", type=Path, nargs="+", help="Completed fixed-block diagnostic directories; match requested 25%-label seeds/policies")
    parser.add_argument("--fixture-smoke", action="store_true", help="Only SYNTHETIC_SMOKE input; watermark and prefix every fixture figure")
    args = parser.parse_args(argv)
    seeds = [0, 1, 2] if args.seeds is None else sorted(args.seeds)
    oracle_sigmas = sorted(args.oracle_noise_stds)
    try:
        if len(set(seeds)) != len(seeds) or any(seed < 0 for seed in seeds):
            raise ValueError("Training seeds must be unique nonnegative integers")
        if len(set(oracle_sigmas)) != len(oracle_sigmas) or any(s not in SIGMAS for s in oracle_sigmas) or PRIMARY_SIGMA not in oracle_sigmas:
            raise ValueError("Oracle severities must be unique normal severities and include primary .10")
        output = args.output.expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"Output exists; use a fresh directory: {output}")
        input_bytes = args.summary.read_bytes()
        data = collect_values(json.loads(input_bytes), seeds, oracle_sigmas, args.fixture_smoke)
        if args.diagnostics:
            data["graph_diagnostics"] = collect_graph_diagnostics(args.diagnostics, data)
        data.update(input_summary=str(args.summary.resolve()), input_sha256=hashlib.sha256(input_bytes).hexdigest(),
                    plotting_script_sha256=sha256(__file__), analysis="matched-seed descriptive robustness figures")
        output.mkdir(parents=True, exist_ok=False)
        data["figure_files"] = render_figures(data, output)
        (output / "figure_data.json").write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
