"""Read-only training curves from sealed REAL_SCRATCH runs; no model execution.

Primary chart: 25%-room labels, policies dynamic/geometry_limited/static_xyz,
training seeds 0/1/2. Optional 100%-label dynamic control appears only in seed 0.
Only newline-committed, fully validated epoch records are plotted. A trailing
partial JSONL line may be ignored only with independently verified live PID
identity. Any incomplete run forces a conspicuous in-progress label.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

EXPERIMENT = Path(__file__).resolve().parents[1]
REPO = Path(__file__).resolve().parents[4]
POLICIES = ("dynamic", "geometry_limited", "static_xyz")
COLORS = {"dynamic": "#0072B2", "geometry_limited": "#009E73", "static_xyz": "#D55E00"}
CLASS_NAMES = ["ceiling", "floor", "wall", "beam", "column", "window", "door", "table", "chair", "sofa", "bookcase", "board", "clutter"]
EXPECTED_ROOMS, EXPECTED_POINTS = 42, 39_241_568


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def file_sha(path):
    return sha_bytes(Path(path).read_bytes())


def digest(value):
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def read_json(path):
    for _ in range(3):
        raw = Path(path).read_bytes()
        try:
            return json.loads(raw), sha_bytes(raw)
        except json.JSONDecodeError:
            pass
    raise ValueError(f"Invalid JSON, including after bounded read retries: {path}")


def live_identity(snapshot, process_evidence):
    """Check exact PID starttime and raw argv SHA; registry words are insufficient."""
    for recorded in process_evidence:
        if str(snapshot) not in recorded.get("command", ""):
            continue
        process = Path("/proc") / str(recorded["pid"])
        try:
            stat = (process / "stat").read_text().rsplit(") ", 1)[1].split()
            raw_command = (process / "cmdline").read_bytes()
            argv = [part.decode() for part in raw_command.rstrip(b"\0").split(b"\0")]
            checked = (stat[0] != "Z" and stat[19] == str(recorded["starttime"]) and
                       sha_bytes(raw_command) == recorded["command_sha256"] and
                       "--config" in argv and Path(argv[argv.index("--config") + 1]).resolve() == snapshot)
            if checked:
                return {"verified_live": True, "pid": recorded["pid"], "starttime": stat[19],
                        "command_sha256": sha_bytes(raw_command)}
        except (OSError, ValueError, IndexError):
            continue
    return {"verified_live": False, "note": "No matching live PID/starttime/raw-argv identity was verified."}


def parse_epoch_log(raw, verified_live):
    lines = raw.splitlines(keepends=True)
    records, ignored = [], 0
    for index, line in enumerate(lines):
        if not line.endswith(b"\n"):
            if index == len(lines) - 1 and verified_live:
                ignored = len(line)
                break
            raise ValueError("Uncommitted/partial final JSONL line without a verified live process")
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid committed epoch JSONL line {index + 1}") from exc
    return records, ignored


def validate_epoch(row, expected_epoch, config, manifest, expected_room_points, previous_best):
    if type(row["epoch"]) is not int or row["epoch"] != expected_epoch or expected_epoch > config["epochs"]:
        raise ValueError("Epochs must be consecutive integers 1..configured epochs")
    if row["kind"] != "REAL_SCRATCH" or not math.isfinite(row["train_loss"]) or row["train_loss"] < 0:
        raise ValueError("Invalid real training loss/kind")
    val = row["val"]
    if (val["kind"] != "REAL_SCRATCH" or val["graph_mode"] != config["graph_mode"] or
        val["geometry_k"] != config["geometry_k"] or val["rgb_noise_std"] != 0 or
        val["noise_seed"] != 0 or val["clean_graph_replay"] is not False):
        raise ValueError("Epoch validation must use the matched clean normal graph policy")
    if val["counted_points"] != EXPECTED_POINTS or val["class_names"] != CLASS_NAMES or val["miou_class_count"] != 13:
        raise ValueError("Epoch must cover all 39,241,568 validation points and 13 classes")
    rooms = val["rooms"]
    if len(rooms) != EXPECTED_ROOMS or len({r["room_id"] for r in rooms}) != EXPECTED_ROOMS:
        raise ValueError("Epoch must evaluate exactly 42 distinct validation rooms")
    counts = {}
    for room in rooms:
        if room["coverage"] != 1 or room["raw_points"] <= 0 or room["covered_points"] != room["raw_points"]:
            raise ValueError("Invalid all-point room coverage")
        counts[room["room_id"]] = room["raw_points"]
    if counts != expected_room_points or set(counts) != set(manifest["val"]) or sum(counts.values()) != EXPECTED_POINTS:
        raise ValueError("Epoch room/point coverage differs from the sealed validation protocol")
    confusion = val["confusion"]
    if len(confusion) != 13 or any(len(r) != 13 for r in confusion) or any(type(v) is not int or v < 0 for r in confusion for v in r):
        raise ValueError("Invalid 13-class confusion matrix")
    if sum(map(sum, confusion)) != EXPECTED_POINTS or len(val["per_class"]) != 13:
        raise ValueError("Confusion/per-class counts disagree with full validation coverage")
    ious = []
    for index, item in enumerate(val["per_class"]):
        target = sum(confusion[index]); predicted = sum(r[index] for r in confusion)
        intersection = confusion[index][index]; union = target + predicted - intersection
        if (item["name"] != CLASS_NAMES[index] or item["target_points"] != target or item["predicted_points"] != predicted or
            item["intersection"] != intersection or item["union"] != union or union <= 0 or
            not math.isclose(item["iou"], intersection / union, abs_tol=1e-9)):
            raise ValueError("Per-class IoU disagrees with the epoch confusion matrix")
        ious.append(item["iou"])
    score = statistics.mean(ious)
    accuracy = sum(confusion[i][i] for i in range(13)) / EXPECTED_POINTS
    if (not math.isclose(score, row["val_mIoU"], abs_tol=1e-9) or not math.isclose(score, val["mIoU"], abs_tol=1e-9) or
        not math.isclose(accuracy, val["point_accuracy"], abs_tol=1e-9) or
        not math.isclose(accuracy, row["val_point_accuracy"], abs_tol=1e-9)):
        raise ValueError("Epoch headline metrics disagree with full validation counts")
    improved = score > previous_best
    if type(row["best_checkpoint_updated"]) is not bool or row["best_checkpoint_updated"] != improved:
        raise ValueError("Best checkpoint update flag disagrees with clean-validation selection")
    return max(previous_best, score)


def load_training(entry, process_evidence):
    snapshot = Path(entry["snapshot"]).resolve()
    config, snapshot_sha = read_json(snapshot)
    seal, seal_sha = read_json(entry["manifest"])
    if (seal["run_id"] != entry["run_id"] or Path(seal["snapshot_path"]).resolve() != snapshot or
        seal["snapshot_sha256"] != snapshot_sha or seal["source_dirty"] or seal["source_git_state"] != "clean"):
        raise ValueError("Sealed run/config identity mismatch")
    if config["kind"] != "REAL_SCRATCH" or config["rgb_noise_std"] != 0 or config["noise_seed"] != 0 or config["clean_graph_replay"]:
        raise ValueError("Training curves require real, clean-only, normal-policy runs")
    output = Path(config["output_dir"]).expanduser()
    output = output.resolve() if output.is_absolute() else (REPO / output).resolve()
    runtime_config, runtime_sha = read_json(output / "config.json")
    normalized = dict(config)
    for key in ("data_root", "cache_root"):
        normalized[key] = str(Path(config[key]).expanduser().resolve())
    if runtime_config != normalized:
        raise ValueError("Runtime training config differs from sealed snapshot")
    provenance, provenance_sha = read_json(output / "provenance.json")
    manifest, manifest_sha = read_json(output / "manifest.json")
    if provenance["config_sha256"] != runtime_sha or provenance["manifest_sha256"] != manifest_sha or provenance["kind"] != "REAL_SCRATCH":
        raise ValueError("Training config/manifest/provenance SHA mismatch")
    if provenance["git_head"] != seal["source_commit"] or provenance["seed"] != config["seed"] or provenance["split_seed"] != config["split_seed"]:
        raise ValueError("Training provenance source/seed differs from sealed run")
    if manifest["kind"] != "REAL_SCRATCH" or manifest["class_names"] != CLASS_NAMES or len(manifest["val"]) != EXPECTED_ROOMS:
        raise ValueError("Invalid real validation manifest/class schema")
    if any(p.startswith("Area_5/") for p in manifest["val"]) or set(manifest["val"]) & (set(manifest["train_pool"]) | set(manifest["test"])):
        raise ValueError("Validation rooms overlap training/test or include Area_5")
    room_points = {}
    for room_id in manifest["val"]:
        metadata_file = output / "cache_provenance" / room_id / "metadata.json"
        metadata, metadata_sha = read_json(metadata_file)
        if metadata_sha != provenance["room_metadata_sha256"][room_id]:
            raise ValueError("Validation cache metadata SHA mismatch")
        room_points[room_id] = metadata["num_points"]
    if sum(room_points.values()) != EXPECTED_POINTS:
        raise ValueError("Validation cache metadata does not contain 39,241,568 points")
    status, status_sha = read_json(output / "run.json")
    identity = live_identity(snapshot, process_evidence)
    raw = (output / "epochs.jsonl").read_bytes()
    latest_status, latest_status_sha = read_json(output / "run.json")
    if latest_status != status:
        status, status_sha = latest_status, latest_status_sha
        raw = (output / "epochs.jsonl").read_bytes()
    if status["kind"] != "REAL_SCRATCH" or status["mode"] != "train" or status["split"] != "val":
        raise ValueError("Training run status has mismatched kind/mode/split")
    records, ignored = parse_epoch_log(raw, identity["verified_live"] and status["status"] == "running")
    previous_best = -1.
    for epoch, row in enumerate(records, 1):
        previous_best = validate_epoch(row, epoch, config, manifest, room_points, previous_best)
    complete = status["status"] == "complete"
    if complete and len(records) != config["epochs"]:
        raise ValueError("Completed run does not contain every configured epoch")
    best_epoch, validation_sha, checkpoint_sha = None, None, None
    if complete:
        selected, validation_sha = read_json(output / "validation.json")
        best_row = max(records, key=lambda r: r["val_mIoU"])
        if selected["epoch"] != best_row["epoch"] or not math.isclose(selected["mIoU"], best_row["val_mIoU"], abs_tol=1e-9):
            raise ValueError("Selected clean-validation checkpoint epoch/score differs from training log")
        if any(selected.get(k) != v for k, v in best_row["val"].items()):
            raise ValueError("Selected clean-validation snapshot differs from the selected epoch metrics")
        best_epoch = selected["epoch"]
        checkpoint_sha = file_sha(output / "best.pt")
        if not (output / "last.pt").is_file():
            raise ValueError("Completed run missing last.pt")
    values = [{"epoch": r["epoch"], "train_ce": r["train_loss"], "clean_val_miou_pct": 100*r["val_mIoU"],
               "best_checkpoint_updated": r["best_checkpoint_updated"], "epoch_record_sha256": digest(r)} for r in records]
    return {"name": entry["name"], "run_id": entry["run_id"], "seed": config["seed"],
            "graph_mode": config["graph_mode"], "geometry_k": config["geometry_k"], "label_fraction": config["label_fraction"],
            "configured_epochs": config["epochs"], "completed_epochs": len(records), "complete": complete,
            "status": status["status"], "liveness": identity, "ignored_live_partial_bytes": ignored,
            "selected_best_epoch": best_epoch, "best_checkpoint_sha256": checkpoint_sha,
            "source_log": str(output / "epochs.jsonl"), "source_log_sha256": sha_bytes(raw), "captured_log_bytes": len(raw),
            "output_dir": str(output), "epoch_values": values,
            "input_sha256": {"sealed_manifest": seal_sha, "snapshot": snapshot_sha, "runtime_config": runtime_sha,
                             "provenance": provenance_sha, "manifest": manifest_sha, "run_status": status_sha,
                             "selected_validation": validation_sha},
            "source_commit": provenance["git_head"], "source_sha256": provenance["source_sha256"],
            "room_metadata_sha256": {room: provenance["room_metadata_sha256"][room] for room in manifest["val"]},
            "manifest_identity": digest(manifest), "validation_room_points": room_points,
            "training_protocol": digest({k:v for k,v in config.items() if k not in
                {"seed", "graph_mode", "geometry_k", "label_fraction", "output_dir", "device"}})}


def collect_runs(sealed_runs):
    entries, sealed_sha = read_json(sealed_runs)
    experiment_state = Path(sealed_runs).resolve().parent / "run.json"
    experiment, experiment_sha = read_json(experiment_state)
    runs = [load_training(e, experiment.get("process_evidence", [])) for e in entries]
    primary, controls = {}, []
    for run in runs:
        key = run["graph_mode"], run["seed"]
        if run["label_fraction"] == .25 and key[0] in POLICIES and key[1] in (0,1,2):
            if key in primary:
                raise ValueError("Duplicate primary policy/seed training run")
            primary[key] = run
        elif run["label_fraction"] == 1. and key == ("dynamic", 0):
            controls.append(run)
        else:
            raise ValueError("Unexpected training policy, seed or label budget in sealed cohort")
    missing = [(p,s) for p in POLICIES for s in (0,1,2) if (p,s) not in primary]
    if missing or len(controls) > 1:
        raise ValueError(f"Missing primary runs or multiple controls: {missing}")
    if (len({r["manifest_identity"] for r in runs}) != 1 or len({digest(r["source_sha256"]) for r in runs}) != 1 or
        len({r["training_protocol"] for r in runs}) != 1):
        raise ValueError("Training runs use mismatched validation data or model source")
    return primary, controls, {"sealed_runs_sha256": sealed_sha, "experiment_state_sha256": experiment_sha,
                               "experiment_state": str(experiment_state)}


def render(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True, sharey="row")
    candidates = {r["geometry_k"] for r in data["runs"] if r["graph_mode"] == "geometry_limited"}
    if len(candidates) != 1:
        raise ValueError("Geometry candidate budget changes across training seeds")
    labels = {"dynamic": "Dynamic", "geometry_limited": f"Geometry-limited ({next(iter(candidates))} candidates)", "static_xyz": "Static XYZ"}
    max_epochs = max(r["configured_epochs"] for r in data["runs"])
    for seed in (0,1,2):
        column = [r for r in data["runs"] if r["seed"] == seed]
        progress = []
        for run in column:
            control = run["label_fraction"] == 1.
            color = "#777777" if control else COLORS[run["graph_mode"]]
            style = "--" if control else "-"
            values = run["epoch_values"]
            epochs = [v["epoch"] for v in values]
            for ax, field in zip(axes[:,seed], ("train_ce", "clean_val_miou_pct")):
                ax.plot(epochs, [v[field] for v in values], color=color, linestyle=style, linewidth=1.7)
                if data["all_complete"] and run["selected_best_epoch"] is not None:
                    point = values[run["selected_best_epoch"] - 1]
                    ax.plot(point["epoch"], point[field], marker="*", markersize=9, color=color,
                            markeredgecolor="white", markeredgewidth=.45, linestyle="None")
            short = "100% control" if control else {"dynamic":"Dynamic", "geometry_limited":"Geometry-limited", "static_xyz":"Static XYZ"}[run["graph_mode"]]
            progress.append(f"{short} {run['completed_epochs']}/{run['configured_epochs']}")
        axes[0,seed].set_title(f"Training seed {seed}", fontsize=11)
        for ax in axes[:,seed]:
            ax.grid(axis="y", alpha=.25)
            ax.set_xlim(.5, max_epochs+.5)
            ax.set_ylim(bottom=0)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=7))
        axes[1,seed].set_xlabel("Epoch")
        progress_lines = " · ".join(progress[:2]) + "\n" + " · ".join(progress[2:])
        fig.text((seed+.5)/3, .07, progress_lines, ha="center", va="bottom", fontsize=7.8)
    axes[0,0].set_ylabel("Training cross-entropy")
    axes[1,0].set_ylabel("Clean validation mIoU (%)")
    handles = [Line2D([],[],color=COLORS[p],linewidth=2,label=labels[p]) for p in POLICIES]
    if any(r["label_fraction"] == 1. for r in data["runs"]):
        handles.append(Line2D([],[],color="#777777",linestyle="--",linewidth=2,label="Dynamic, 100% labels (control)"))
    if data["all_complete"]:
        handles.append(Line2D([],[],marker="*",linestyle="None",color="#333333",markersize=9,label="Selected clean-validation epoch"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5,.925), ncol=3, frameon=False, fontsize=9)
    if data["all_complete"]:
        title = "Completed clean-only training · primary curves: 25% labeled rooms"
        title_color = "#222222"
    else:
        title, title_color = "TRAINING IN PROGRESS / NOT FINAL RESULTS", "#b00020"
        fig.text(.5,.95,"Clean-only training · primary curves: 25% labeled rooms",ha="center",fontsize=10)
        fig.text(.5,.51,"TRAINING IN PROGRESS / NOT FINAL RESULTS",ha="center",va="center",
                 fontsize=26,rotation=12,color="#b00020",alpha=.20)
    fig.suptitle(title,fontsize=15,color=title_color,y=.985)
    note = ("Each curve is one training seed; no SD/CI is implied. Validation: 42 rooms, 39,241,568 raw points, 13 classes.\n"
            "Only completed all-point validation epochs are shown. " +
            ("Stars identify best clean-validation checkpoint epochs; these are validation selection scores." if data["all_complete"] else
             "Rolling clean-validation scores are provisional; training may progress after this read-only snapshot."))
    fig.text(.5,.012,note,ha="center",va="bottom",fontsize=8)
    fig.tight_layout(rect=(0,.14,1,.86))
    names=[]
    stem="training_curves_completed" if data["all_complete"] else "training_curves_in_progress"
    for suffix in ("png","pdf"):
        name=stem+"."+suffix
        fig.savefig(output/name,dpi=300,bbox_inches="tight",facecolor="white")
        names.append(name)
    plt.close(fig)
    return names


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed-runs",type=Path,default=EXPERIMENT/"sealed-runs.json")
    parser.add_argument("--output",type=Path,required=True,help="Fresh output directory")
    parser.add_argument("--include-control",action="store_true",help="Grey dashed 100%-label dynamic control, seed0 column only")
    args=parser.parse_args(argv)
    try:
        output=args.output.expanduser().resolve()
        if output.exists():
            raise FileExistsError(f"Output exists; use a fresh directory: {output}")
        started=datetime.now(timezone.utc).isoformat()
        primary,controls,provenance=collect_runs(args.sealed_runs)
        chosen=[primary[p,s] for s in (0,1,2) for p in POLICIES]+(controls if args.include_control else [])
        data={"kind":"REAL_SCRATCH","scope":"Individual-seed clean-only training and validation checkpoint-selection curves; not final test results",
              "all_complete":all(r["complete"] for r in chosen),"include_100percent_control":args.include_control,
              "captured_at_utc_start":started,"captured_at_utc_end":datetime.now(timezone.utc).isoformat(),
              "sealed_runs":str(args.sealed_runs.resolve()),"script_sha256":file_sha(__file__),
              "expected_val_rooms":EXPECTED_ROOMS,"expected_val_points":EXPECTED_POINTS,"class_names":CLASS_NAMES,
              "uncertainty_policy":"Separate individual training-seed curves; no SD, confidence intervals or final-performance claim.",
              "runs":chosen,"input_provenance":provenance}
        output.mkdir(parents=True,exist_ok=False)
        data["figure_files"]=render(data,output)
        (output/"figure_data.json").write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")
    except (ValueError,KeyError,OSError,TypeError) as exc:
        parser.error(str(exc))
    print(output)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
