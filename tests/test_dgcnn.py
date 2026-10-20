import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(SRC / "models"), str(SRC / "data")]
import dgcnn as D  # noqa: E402
import s3dis  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else []) + (
    ["mps"] if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else [])


def _x(B=2, C=6, N=64, seed=0, device="cpu"):
    return torch.randn(B, C, N, generator=torch.Generator().manual_seed(seed)).to(device)


def test_knn_matches_bruteforce():
    x = _x(2, 3, 50)
    idx = D.knn(x, 7)
    assert idx.shape == (2, 50, 7)
    ref = torch.cdist(x.transpose(1, 2), x.transpose(1, 2)).topk(7, dim=-1, largest=False)[1]
    assert torch.equal(idx.sort(-1)[0], ref.sort(-1)[0])
    assert torch.equal(idx[..., 0], torch.arange(50).expand(2, 50))          # self is the nearest neighbour


def test_knn_rejects_too_few_points():
    with pytest.raises(ValueError, match="N >= k"):
        D.knn(_x(1, 3, 5), 20)
    with pytest.raises(ValueError):
        D.knn(torch.zeros(3, 5), 2)


def test_edge_features_construction():
    x = _x(2, 4, 30)
    idx = D.knn(x, 5)
    e = D.edge_features(x, idx)
    assert e.shape == (2, 8, 30, 5)
    for b, n, j in [(0, 0, 0), (1, 17, 3), (1, 29, 4)]:
        xi, xj = x[b, :, n], x[b, :, idx[b, n, j]]
        assert torch.allclose(e[b, :4, n, j], xj - xi) and torch.allclose(e[b, 4:, n, j], xi)
    assert torch.allclose(e[..., 0][:, :4], torch.zeros(2, 4, 30), atol=1e-6)  # j=0 is self -> zero offset


def test_to_model_input_layout():
    f = np.arange(12, dtype=np.float32).reshape(2, 6)       # N=2 points, 6 channels
    t = D.to_model_input(f)
    assert t.shape == (1, 6, 2) and t.is_contiguous() and torch.equal(t[0, :, 1], torch.tensor(f[1]))
    assert D.to_model_input(np.stack([f, f])).shape == (2, 6, 2)
    with pytest.raises(ValueError):
        D.to_model_input(np.zeros((4, 5)))


@pytest.mark.parametrize("device", DEVICES)
def test_shapes_finite_and_embedding(device):
    m = D.DGCNNSeg().to(device).eval()
    x = _x(2, 6, 128, device=device)
    with torch.no_grad():
        y, emb = m(x, return_embedding=True)
    assert y.shape == (2, 13, 128) and emb.shape == (2, 256, 128)
    assert torch.isfinite(y).all() and torch.isfinite(emb).all()
    assert torch.allclose(m.encoder.eval()(x), emb, atol=1e-5)               # encoder alone == embedding


@pytest.mark.parametrize("device", DEVICES)
def test_gradients_reach_every_parameter_and_input(device):
    m = D.DGCNNSeg().to(device).train()
    x = _x(2, 6, 64, device=device).requires_grad_()
    y = torch.randint(0, 13, (2, 64), device=device)
    torch.nn.functional.cross_entropy(m(x), y).backward()
    for n, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), n
        assert p.grad.abs().sum() > 0, f"zero grad: {n}"
    assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0


def test_deterministic_inference_and_point_permutation_equivariance():
    torch.manual_seed(0)
    m = D.DGCNNSeg().eval()
    x = _x(2, 6, 96)
    with torch.no_grad():
        a, b = m(x), m(x)
        perm = torch.randperm(96, generator=torch.Generator().manual_seed(1))
        c = m(x[:, :, perm])
    assert torch.equal(a, b)
    assert torch.allclose(a[:, :, perm], c, atol=1e-4)


def test_parameter_count_and_bad_input():
    m = D.DGCNNSeg()
    assert D.count_parameters(m) == 983_181     # pinned (hand-checked: convs 978,957 + BN 4,224): catches accidental architecture changes
    with pytest.raises(ValueError):
        m(torch.zeros(1, 6, 10))                # N < k


def _real_root():
    try:
        return s3dis.find_root()
    except FileNotFoundError:
        return None


@pytest.mark.skipif(_real_root() is None, reason="real S3DIS not available")
def test_real_s3dis_samples_through_model():
    root = _real_root()
    room = s3dis.load_room(root, "Area_1", "office_1")
    batch = [s3dis.make_sample(room, n=1024, seed=s) for s in range(2)]
    feats = np.stack([b[0] for b in batch])                  # (B, N, 6)
    labels = torch.from_numpy(np.stack([b[1] for b in batch]))
    x = D.to_model_input(feats)
    assert feats.shape == (2, 1024, 6) and x.shape == (2, 6, 1024)
    assert torch.equal(x[0, 5], torch.from_numpy(feats[0, :, 5]))   # channel/point axes swapped, not scrambled
    m = D.DGCNNSeg().eval()
    with torch.no_grad():
        y = m(x)
    assert y.shape == (2, 13, 1024) and torch.isfinite(y).all()
    loss = torch.nn.functional.cross_entropy(y, labels)
    assert 1.0 < loss.item() < 6.0                           # near ln(13)=2.56 for an untrained model
