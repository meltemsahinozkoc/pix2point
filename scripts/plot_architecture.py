"""Draw the student architecture with tensor shapes recorded from a forward pass of the pilot models (B=1, N=1024).

    python scripts/plot_architecture.py

Uses the classes the distillation pilot trained (`DistillStudent`, `DGCNNSegWithGraphPolicy`, dynamic graph)
with the settings of configs_exp/distill-pilot. Writes docs/figures/dgcnn_architecture.{png,pdf}.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
from distillation.model import DistillStudent  # noqa: E402
from models import dgcnn  # noqa: E402
from models.graph_variants import DGCNNSegWithGraphPolicy  # noqa: E402

N, K, EMB, TEACHER_DIM = 1024, 20, 1024, 384
student = DistillStudent(k=K, emb_dims=EMB, teacher_dim=TEACHER_DIM).eval()
seg = DGCNNSegWithGraphPolicy(k=K, emb_dims=EMB, graph_mode="dynamic").eval()
enc = student.encoder
shapes = {}
for name, mod in [("ec1", enc.ec1), ("ec2", enc.ec2), ("ec3", enc.ec3), ("glob", enc.glob), ("head", enc.head)]:
    mod.register_forward_hook(lambda m, i, o, name=name: shapes.update({name: (tuple(i[0].shape), tuple(o.shape))}))
with torch.no_grad():
    x = torch.zeros(1, 6, N)
    emb = enc(x)
    proj = student.projection(emb)
    logits = seg(x)


def s(t):
    return "(" + ", ".join("B" if i == 0 else str(v) for i, v in enumerate(t)) + ")"


p_enc, p_proj, p_cls = (dgcnn.count_parameters(m) for m in (enc, student.projection, seg.classifier))
W, H, GAP = 1.6, 1.15, 0.22
chain = [  # (title, body, colour)
    ("Input points", f"xy: block-centred\nz: above floor\nrgb / 255\n{s(x.shape)}", "#f0f0f0"),
    ("EdgeConv 1", f"kNN on xyz, k={K}\nMLP 12→64→64\nmax over k\n{s(shapes['ec1'][1][:3])}", "#deebf7"),
    ("EdgeConv 2", f"kNN on features\nMLP 128→64→64\nmax over k\n{s(shapes['ec2'][1][:3])}", "#deebf7"),
    ("EdgeConv 3", f"kNN on features\nMLP 128→64\nmax over k\n{s(shapes['ec3'][1][:3])}", "#deebf7"),
    ("Global feature", f"concat 3×64\nconv 192→{EMB}\nmax over N\n(B, {EMB}, 1)", "#deebf7"),
    ("Point embedding", f"[global ; local]\n1216 channels\nconv →512→256\n{s(emb.shape)}", "#9ecae1"),
]
heads = [
    ("Projection head", f"stage 1 (distillation)\nConv1d 256→{TEACHER_DIM}\ncosine vs DINOv2-S\n{s(proj.shape)}", "#fdd0a2", 1.85),
    ("Segmentation head", f"stage 2 (fine-tuning)\ndropout, Conv1d 256→13\ncross-entropy vs labels\n{s(logits.shape)}", "#c7e9c0", 0.15),
]

fig, ax = plt.subplots(figsize=(11, 3.3))


def box(x0, yc, title, body, colour, w=W):
    ax.add_patch(FancyBboxPatch((x0, yc - H / 2), w, H, boxstyle="round,pad=0.03,rounding_size=0.06",
                                fc=colour, ec="#444", lw=0.8))
    ax.text(x0 + w / 2, yc + H / 2 - 0.15, title, ha="center", va="center", fontsize=8.5, weight="bold")
    ax.text(x0 + w / 2, yc - 0.1, body, ha="center", va="center", fontsize=8, linespacing=1.25)


def arrow(xa, ya, xb, yb):
    ax.annotate("", xy=(xb, yb), xytext=(xa, ya), arrowprops=dict(arrowstyle="-|>", color="#444", lw=0.9))


y = 1.0
for i, (title, body, colour) in enumerate(chain):
    x0 = i * (W + GAP)
    box(x0, y, title, body, colour)
    if i:
        arrow(x0 - GAP, y, x0, y)
xh = len(chain) * (W + GAP) + 0.55
for title, body, colour, yh in heads:
    box(xh, yh, title, body, colour, w=2.0)
    xa = len(chain) * (W + GAP) - GAP
    arrow(xa, y, xh, yh)
ax.annotate("", xy=(4 * (W + GAP) - 0.05, y - H / 2 - 0.12), xytext=(W + GAP + 0.05, y - H / 2 - 0.12),
            arrowprops=dict(arrowstyle="-", color="#888", lw=0.8, ls="--"))
ax.text(2.5 * (W + GAP) + W / 2 - 0.4, y - H / 2 - 0.3, "local features x1, x2, x3 (skip connections)",
        ha="center", fontsize=8, color="#555")
ax.text(0, 2.75, f"Encoder {p_enc:,} parameters (transferred between stages); projection {p_proj:,}; "
                 f"classifier {p_cls:,}. BatchNorm + LeakyReLU(0.2) after every hidden conv.",
        fontsize=8.5, color="#333")
ax.set_xlim(-0.1, xh + 2.1)
ax.set_ylim(-0.5, 2.9)
ax.axis("off")
out = REPO / "docs/figures"
out.mkdir(parents=True, exist_ok=True)
fig.tight_layout(pad=0.2)
for ext in ("png", "pdf"):
    fig.savefig(out / f"dgcnn_architecture.{ext}", dpi=200)
print(p_enc, p_proj, p_cls)
