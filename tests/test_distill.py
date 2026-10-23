import sys
from pathlib import Path

import numpy as np
import pytest
import torch

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path[:0] = [str(SRC / "models"), str(SRC / "data"), str(SRC / "mock")]
import dgcnn as D  # noqa: E402
import distill  # noqa: E402
import mock_teacher  # noqa: E402
import s3dis  # noqa: E402
import targets as T  # noqa: E402

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _x(B=2, N=64, seed=0, device="cpu"):
    return torch.randn(B, 6, N, generator=torch.Generator().manual_seed(seed)).to(device)


@pytest.mark.parametrize("device", DEVICES)
def test_distill_shapes_and_embedding(device):
    m = distill.DGCNNDistill().to(device).eval()
    with torch.no_grad():
        out, emb = m(_x(device=device), return_embedding=True)
    assert out.shape == (2, 384, 64) and emb.shape == (2, 256, 64)
    assert distill.ProjectionHead()(torch.zeros(3, 256, 10)).shape == (3, 384, 10)
    assert D.count_parameters(m.projector) == 256 * 384 + 384


@pytest.mark.parametrize("device", DEVICES)
def test_cosine_loss_gradients_reach_every_parameter(device):
    m = distill.DGCNNDistill().to(device).train()
    target = torch.randn(2, 64, 384, device=device)
    valid = torch.rand(2, 64, generator=torch.Generator().manual_seed(0)).to(device) < 0.5
    loss, n = distill.masked_cosine_loss(m(_x(device=device)), target, valid)
    loss.backward()
    assert n == int(valid.sum()) and torch.isfinite(loss)
    for name, p in m.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0, name


def test_masked_cosine_values_and_masking():
    t = torch.randn(1, 4, 8)
    pred = torch.stack([t[0, 0], -t[0, 1], 5 * t[0, 2], torch.randn(8)], dim=1)[None]   # (1, 8, 4)
    valid = torch.tensor([[True, True, True, False]])
    loss, n = distill.masked_cosine_loss(pred, t, valid)
    assert n == 3 and torch.isclose(loss, torch.tensor(2.0 / 3), atol=1e-5)   # (0 + 2 + 0) / 3, scale-invariant
    t_bad = t.clone()
    t_bad[0, 3] = float("nan")                                                # invalid entries are ignored
    p = pred.clone().requires_grad_()
    loss_bad, _ = distill.masked_cosine_loss(p, t_bad, valid)
    loss_bad.backward()
    assert torch.isclose(loss_bad, loss) and torch.isfinite(p.grad).all() and p.grad[0, :, 3].abs().sum() == 0


def test_zero_valid_matches_gives_zero_loss_and_zero_grads():
    m = distill.DGCNNDistill().train()
    loss, n = distill.masked_cosine_loss(m(_x()), torch.randn(2, 64, 384), torch.zeros(2, 64, dtype=torch.bool))
    assert n == 0 and loss.item() == 0.0 and loss.requires_grad
    loss.backward()
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in m.parameters())


def test_cosine_loss_rejects_wrong_layout():
    with pytest.raises(ValueError):
        distill.masked_cosine_loss(torch.zeros(2, 384, 64), torch.zeros(2, 384, 64), torch.ones(2, 64, dtype=bool))
    with pytest.raises(ValueError):
        distill.masked_cosine_loss(torch.zeros(2, 384, 64), torch.zeros(2, 64, 384), torch.ones(64, dtype=bool))


def test_encoder_checkpoint_transfers_to_segmentation(tmp_path):
    torch.manual_seed(0)
    src = distill.DGCNNDistill().train()
    loss, _ = distill.masked_cosine_loss(src(_x()), torch.randn(2, 64, 384), torch.ones(2, 64, dtype=torch.bool))
    loss.backward()
    with torch.no_grad():                                       # perturb so weights differ from any fresh init
        for p in src.encoder.parameters():
            p.add_(0.01 * p.grad.sign())
    src(_x())                                                   # update BN running stats
    path = tmp_path / "enc.pt"
    distill.save_encoder(src, path, stage="distill", step=1)

    seg = D.DGCNNSeg()
    cls_before = seg.classifier.weight.clone()
    ckpt = distill.load_encoder(seg, path)
    assert ckpt["meta"] == {"stage": "distill", "step": 1}
    for (k, a), b in zip(src.encoder.state_dict().items(), seg.encoder.state_dict().values()):
        assert torch.equal(a, b), k
    assert torch.equal(seg.classifier.weight, cls_before)
    src.eval(); seg.eval()
    with torch.no_grad():
        assert torch.equal(src(_x(), return_embedding=True)[1], seg(_x(), return_embedding=True)[1])

    with pytest.raises(ValueError, match="config mismatch"):
        distill.load_encoder(D.DGCNNSeg(k=16), path)


def _room(n=500, seed=0):
    rng = np.random.default_rng(seed)
    xyz = np.round(rng.uniform(0, 3, (n, 3)), 3)
    return s3dis.Room("Area_1", "room_1", xyz, rng.integers(0, 256, (n, 3), dtype=np.uint8),
                      rng.integers(0, 13, n), np.zeros(n, np.int32))


def test_room_targets_gather_save_load(tmp_path):
    feats = np.arange(12, dtype=np.float32).reshape(3, 4)
    t = T.RoomTargets("Area_1", "room_1", np.array([2, 5, 9]), feats, 10, "test")
    f, v = t.gather(np.array([5, 0, 9, 9, 3]))
    assert v.tolist() == [True, False, True, True, False]
    assert np.array_equal(f[0], feats[1]) and np.array_equal(f[2], feats[2]) and not f[1].any()
    T.save_targets(t, tmp_path / "Area_1" / "room_1.npz")
    u = T.load_targets(tmp_path / "Area_1" / "room_1.npz", n_points=10)
    assert u.source == "test" and np.array_equal(u.point_index, t.point_index) and np.array_equal(u.features, feats)
    with pytest.raises(ValueError, match="built for"):
        T.load_targets(tmp_path / "Area_1" / "room_1.npz", n_points=11)
    with pytest.raises(ValueError):
        T.RoomTargets("A", "r", np.array([3, 2]), feats[:2], 10, "x")     # unsorted
    empty = T.RoomTargets("A", "r", np.zeros(0, int), np.zeros((0, 4), np.float32), 10, "x")
    assert not empty.gather(np.arange(4))[1].any()


def test_indices_from_xyz_maps_across_orderings():
    r = _room()
    perm = np.random.default_rng(1).permutation(len(r))
    query = np.vstack([r.xyz[perm], [[99.0, 99.0, 99.0]]])
    idx = T.indices_from_xyz(r.xyz, query + 1e-5)              # float noise below the grid resolution
    assert idx[-1] == -1
    assert np.allclose(r.xyz[idx[:-1]], r.xyz[perm])
    dup = np.vstack([r.xyz, r.xyz[:1]])                         # duplicate position -> lowest index
    assert T.indices_from_xyz(dup, r.xyz[:1])[0] == 0


def test_mock_targets_deterministic_and_masked():
    r = _room(2000)
    a, b = mock_teacher.mock_room_targets(r), mock_teacher.mock_room_targets(r)
    assert a.source == "mock" and a.dim == 384 and a.n_points == 2000
    assert np.array_equal(a.point_index, b.point_index) and np.array_equal(a.features, b.features)
    assert 0.5 < len(a.point_index) / 2000 < 0.7
    assert len(mock_teacher.mock_room_targets(r, valid_fraction=0.0).point_index) == 0
    assert not np.array_equal(a.point_index, mock_teacher.mock_room_targets(r, seed=1).point_index)
