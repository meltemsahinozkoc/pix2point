"""Loss curves, validation metrics table and prediction renders for a distillation pilot (CPU only)."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from baseline.common import write_json
from data import s3dis

# Fixed, label-ordered palette (13 classes).
PALETTE = np.array([[230, 230, 230], [150, 110, 70], [120, 160, 220], [250, 190, 60], [200, 90, 200],
                    [80, 200, 200], [220, 60, 60], [60, 160, 60], [250, 120, 20], [150, 60, 20],
                    [90, 60, 160], [40, 40, 40], [170, 170, 120]], np.uint8)


def rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--distill-run", type=Path, required=True)
    ap.add_argument("--finetune-run", action="append", required=True, metavar="NAME=DIR")
    ap.add_argument("--predictions", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if args.out.exists():
        ap.error("--out exists; choose a fresh directory")
    args.out.mkdir(parents=True)
    plt.rcParams.update({"font.size": 13})

    steps, epochs = rows(args.distill_run / "steps.jsonl"), rows(args.distill_run / "epochs.jsonl")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    loss = np.array([s["kd_loss"] for s in steps])
    window = max(1, len(loss) // 60)
    ax[0].plot(loss, color="#bbbbbb", lw=0.6, label="per update")
    ax[0].plot(np.arange(window - 1, len(loss)), np.convolve(loss, np.ones(window) / window, "valid"),
               color="#1f5fa8", lw=2, label=f"moving mean ({window})")
    ax[0].set(xlabel="update", ylabel="1 - cosine (valid points)", title="Distillation loss (train)")
    ax[0].legend()
    e = [r["epoch"] for r in epochs]
    ax[1].plot(e, [r["train_cosine"] for r in epochs], marker="o", label="train blocks")
    if epochs and "monitor" in epochs[0]:
        ax[1].plot(e, [r["monitor"]["cosine"] for r in epochs], marker="s", label="held-out val rooms (all points)")
    ax[1].set(xlabel="epoch", ylabel="mean cosine to teacher", title="Student-teacher agreement")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(args.out / "distill_curves.png", dpi=130)
    plt.close(fig)

    runs = dict(item.split("=", 1) for item in args.finetune_run)
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    table = {}
    for name, directory in runs.items():
        r = rows(Path(directory) / "epochs.jsonl")
        ax[0].plot([x["epoch"] for x in r], [x["train_loss"] for x in r], marker="o", label=name)
        ax[1].plot([x["epoch"] for x in r], [100 * x["val_mIoU"] for x in r], marker="o", label=name)
        best = json.loads((Path(directory) / "validation.json").read_text())
        table[name] = {"best_epoch": best["epoch"], "mIoU": best["mIoU"], "point_accuracy": best["point_accuracy"],
                       "per_class_iou": {c["name"]: c["iou"] for c in best["per_class"]},
                       "counted_points": best["counted_points"], "epochs_run": len(r)}
    ax[0].set(xlabel="epoch", ylabel="cross entropy", title="Fine-tuning loss (train)")
    ax[1].set(xlabel="epoch", ylabel="val mIoU (%)", title="Validation mIoU (all points, val rooms)")
    for a in ax:
        a.legend()
    fig.tight_layout()
    fig.savefig(args.out / "finetune_curves.png", dpi=130)
    plt.close(fig)
    write_json(args.out / "metrics.json", table)
    header = "| Class | " + " | ".join(table) + " |\n|---|" + "---:|" * len(table) + "\n"
    lines = [f"| **mIoU** | " + " | ".join(f"{100 * t['mIoU']:.2f}" for t in table.values()) + " |",
             f"| **Point accuracy** | " + " | ".join(f"{100 * t['point_accuracy']:.2f}" for t in table.values()) + " |",
             f"| Best epoch | " + " | ".join(str(t["best_epoch"]) for t in table.values()) + " |"]
    for c in s3dis.CLASSES:
        vals = [t["per_class_iou"][c] for t in table.values()]
        lines.append(f"| {c} | " + " | ".join("-" if v is None else f"{100 * v:.2f}" for v in vals) + " |")
    (args.out / "metrics.md").write_text(header + "\n".join(lines) + "\n")

    for item in args.predictions:
        name, directory = item.split("=", 1)
        for npz in sorted(Path(directory).glob("*.npz")):
            d = np.load(npz)
            xyz, labels, pred = d["xyz"], d["labels"], d["pred"]
            # Horizontal section below 60% of room height, so the ceiling does not hide the room.
            z0, z1 = xyz[:, 2].min(), xyz[:, 2].max()
            keep = np.flatnonzero(xyz[:, 2] < z0 + 0.6 * (z1 - z0))
            keep = keep[np.random.default_rng(0).permutation(len(keep))[:300_000]]
            keep = keep[np.argsort(xyz[keep, 2])]
            fig, ax = plt.subplots(1, 3, figsize=(18, 6.5))
            for a, colours, title in zip(ax, (d["rgb"][keep], PALETTE[labels[keep]], PALETTE[pred[keep]]),
                                         ("input RGB", "ground truth", f"{name} prediction")):
                a.scatter(xyz[keep, 0], xyz[keep, 1], c=colours / 255., s=1.5, marker=".", linewidths=0)
                a.set_title(title, fontsize=22)
                a.set_aspect("equal")
                a.axis("off")
            acc = (pred == labels).mean()
            fig.suptitle(f"{npz.stem}: point accuracy {100 * acc:.1f}% (top view, below 60% height)", fontsize=20)
            handles = [plt.Line2D([], [], ls="", marker="s", color=PALETTE[i] / 255., label=c)
                       for i, c in enumerate(s3dis.CLASSES)]
            fig.legend(handles=handles, loc="lower center", ncol=7, fontsize=14, frameon=False)
            fig.tight_layout(rect=(0, 0.08, 1, 0.94))
            fig.savefig(args.out / f"pred_{name}_{npz.stem}.png", dpi=110)
            plt.close(fig)
    print((args.out / "metrics.md").read_text())


if __name__ == "__main__":
    main()
