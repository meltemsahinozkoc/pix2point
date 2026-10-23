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
    logits = seg(torch.zeros(1, 6, N))


def s(t):
    return "(" + ", ".join("B" if i == 0 else str(v) for i, v in enumerate(t)) + ")"


k = K
p_enc, p_proj, p_cls = (dgcnn.count_parameters(m) for m in (enc, student.projection, seg.classifier))
boxes = [  # (x, y, w, title, body, colour)
    (0.0, 2.0, 1.8, "Input points", f"xy: block-centred (m)\nz: above floor (m)\nrgb / 255\n{s((1, 6, N))}", "#f0f0f0"),
    (2.0, 2.0, 1.9, "EdgeConv 1", f"kNN on xyz, k={k}\nedges {s(shapes['ec1'][0])}\n"
                                  f"MLP 12→64→64, max over k\n→ {s(shapes['ec1'][1][:3])}", "#deebf7"),
    (4.2, 2.0, 1.9, "EdgeConv 2", f"kNN in feature space\nedges {s(shapes['ec2'][0])}\n"
                                  f"MLP 128→64→64, max\n→ {s(shapes['ec2'][1][:3])}", "#deebf7"),
    (6.4, 2.0, 1.9, "EdgeConv 3", f"kNN in feature space\nedges {s(shapes['ec3'][0])}\n"
                                  f"MLP 128→64, max\n→ {s(shapes['ec3'][1][:3])}", "#deebf7"),
    (8.6, 2.0, 1.9, "Global feature", f"concat local {s(shapes['glob'][0])}\nconv 192→{EMB}, max over N\n"
                                      f"→ (B, {EMB}, 1)", "#deebf7"),
    (10.8, 2.0, 2.4, "Point embedding", f"[global ; local] {s(shapes['head'][0])}\nconv 1216→512→256\n"
                                        f"→ {s(emb.shape)}", "#9ecae1"),
    (13.9, 3.3, 2.5, "Distillation head", f"Conv1d 256→384 (linear)\n→ {s(proj.shape)}\n"
                                          f"masked cosine vs DINOv2-S\ntargets (B, N, 384) + valid (B, N)", "#fdd0a2"),
    (13.9, 0.7, 2.5, "Segmentation head", f"Dropout 0.5, Conv1d 256→13\n→ logits {s(logits.shape)}\n"
                                          f"cross-entropy vs labels (B, N)", "#c7e9c0"),
]
fig, ax = plt.subplots(figsize=(17, 5.2))
H = 1.25
centres = {}
for x, y, w, title, body, colour in boxes:
    ax.add_patch(FancyBboxPatch((x, y - H / 2), w, H, boxstyle="round,pad=0.04,rounding_size=0.08",
                                fc=colour, ec="#444", lw=0.9))
    ax.text(x + w / 2, y + H / 2 - 0.17, title, ha="center", va="center", fontsize=9.5, weight="bold")
    ax.text(x + w / 2, y - 0.1, body, ha="center", va="center", fontsize=7.6, family="monospace", linespacing=1.3)
    centres[title] = (x, y, w)


def arrow(a, b, label=""):
    xa, ya, wa = centres[a]
    xb, yb, _ = centres[b]
    ax.annotate("", xy=(xb - 0.03, yb), xytext=(xa + wa + 0.03, ya),
                arrowprops=dict(arrowstyle="-|>", color="#444", lw=1, shrinkA=0, shrinkB=0))
    if label:
        ax.text((xa + wa + xb) / 2, (ya + yb) / 2 + (0.18 if yb > ya else -0.25), label, ha="center", fontsize=7.5,
                color="#555", style="italic")


chain = ["Input points", "EdgeConv 1", "EdgeConv 2", "EdgeConv 3", "Global feature", "Point embedding"]
for a, b in zip(chain, chain[1:]):
    arrow(a, b)
arrow("Point embedding", "Distillation head", "stage 1")
arrow("Point embedding", "Segmentation head", "stage 2")
ax.annotate("", xy=(8.0, 2.0 - H / 2 - 0.05), xytext=(2.95, 2.0 - H / 2 - 0.05),
            arrowprops=dict(arrowstyle="-", color="#888", lw=0.8, ls="--"))
ax.text(5.5, 2.0 - H / 2 - 0.28, "x1, x2, x3 concatenated (skip connections)", ha="center", fontsize=7.5, color="#666")
ax.text(0.0, 4.35, f"DGCNN student (EdgeConv). Shapes recorded from a forward pass with N={N}; B = batch size.",
        fontsize=10.5, weight="bold")
ax.text(0.0, 4.05, f"Encoder {p_enc:,} params (shared, transferred by checkpoint).  Projection {p_proj:,}.  "
                   f"Classifier {p_cls:,}.  BN + LeakyReLU(0.2) after every conv.", fontsize=8.5, color="#333")
ax.text(13.9, -0.2, "Stage 1 trains encoder + projection; stage 2 loads the encoder\ninto the segmentation model with a fresh classifier.",
        fontsize=7.5, color="#555")
ax.set_xlim(-0.2, 16.6)
ax.set_ylim(-0.5, 4.6)
ax.axis("off")
out = REPO / "docs/figures"
out.mkdir(parents=True, exist_ok=True)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(out / f"dgcnn_architecture.{ext}", dpi=160)
print(shapes, p_enc, p_proj, p_cls)
