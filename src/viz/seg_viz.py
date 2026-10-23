"""Ground truth vs prediction figure for one point block (matplotlib, headless)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

CLASSES = ["ceiling", "floor", "wall", "beam", "column", "window", "door",
           "table", "chair", "sofa", "bookcase", "board", "clutter"]
PALETTE = ["#9ecae1", "#8c6d31", "#bdbdbd", "#e6550d", "#9467bd", "#17becf", "#2ca02c",
           "#d62728", "#1f77b4", "#e377c2", "#bcbd22", "#000000", "#ff9896"]


def plot_gt_vs_pred(xyz: np.ndarray, gt: np.ndarray, pred: np.ndarray, path: str | Path, title: str = "",
                    ignore_index: int | None = None, elev: float = 35, azim: float = -60) -> dict:
    """Save a 3-panel figure (ground truth, prediction, errors) for xyz (N, 3), gt/pred (N,) class ids.

    Returns point accuracy and per-class counts over the plotted points (excluding `ignore_index`).
    """
    xyz, gt, pred = np.asarray(xyz), np.asarray(gt), np.asarray(pred)
    if not (xyz.shape == (len(gt), 3) and gt.shape == pred.shape):
        raise ValueError(f"need xyz (N, 3), gt (N,), pred (N,); got {xyz.shape}, {gt.shape}, {pred.shape}")
    keep = np.ones(len(gt), bool) if ignore_index is None else gt != ignore_index
    correct = (gt == pred) & keep
    acc = float(correct.sum() / max(keep.sum(), 1))
    colors = np.array(PALETTE)
    wrong = keep & ~correct

    fig = plt.figure(figsize=(15, 5.2))
    panels = [("ground truth", colors[gt]), ("prediction", colors[pred]),
              (f"errors ({wrong.sum()} of {keep.sum()} points)", np.where(wrong, "#d62728", "#d9d9d9"))]
    for i, (name, c) in enumerate(panels):
        ax = fig.add_subplot(1, 3, i + 1, projection="3d")
        ax.scatter(*xyz.T, c=c, s=3, linewidths=0, depthshade=False)
        ax.set_box_aspect(np.ptp(xyz, axis=0) + 1e-6)
        ax.view_init(elev, azim)
        ax.set_title(name)
        ax.set_xticklabels([]); ax.set_yticklabels([]); ax.set_zticklabels([])
    present = sorted(set(gt[keep].tolist()) | set(pred[keep].tolist()))
    fig.legend(handles=[Patch(color=PALETTE[k], label=CLASSES[k]) for k in present], loc="lower center",
               ncol=min(len(present), 7), frameon=False)
    fig.suptitle(f"{title}  |  point accuracy {acc:.3f}")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return dict(point_accuracy=acc, n_points=int(keep.sum()),
                gt_counts=np.bincount(gt[keep], minlength=13).tolist(),
                pred_counts=np.bincount(pred[keep], minlength=13).tolist())
