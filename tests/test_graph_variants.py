import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.dgcnn import DGCNNSeg, count_parameters, knn  # noqa: E402
from models.graph_variants import (  # noqa: E402
    DGCNNSegWithGraphPolicy, GRAPH_MODES, knn_in_candidates, nonself_neighbor_jaccard,
)

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _x(device="cpu", channels=6, points=32):
    return torch.randn(2, channels, points, generator=torch.Generator().manual_seed(29)).to(device)


@pytest.mark.parametrize("device", DEVICES)
def test_candidate_knn_matches_bruteforce(device):
    features, xyz = _x(device, channels=8), _x(device, channels=3)
    candidates = knn(xyz, 13)
    actual = knn_in_candidates(features, candidates, 5)
    distances = torch.cdist(features.transpose(1, 2), features.transpose(1, 2)).square()
    expected = candidates.gather(-1, distances.gather(-1, candidates).topk(5, largest=False)[1])
    assert torch.equal(actual.sort(-1)[0], expected.sort(-1)[0])
    assert ((actual.unsqueeze(-1) == candidates.unsqueeze(-2)).any(-1)).all()
    assert not actual.requires_grad


@pytest.mark.parametrize("device", DEVICES)
def test_all_candidates_recovers_global_knn(device):
    features = _x(device, channels=9)
    candidates = knn(_x(device, channels=3), features.size(2))
    assert torch.equal(
        knn_in_candidates(features, candidates, 7).sort(-1)[0],
        knn(features, 7).sort(-1)[0],
    )


@pytest.mark.parametrize("device", DEVICES)
def test_dynamic_matches_original_checkpoint_exactly(device):
    torch.manual_seed(3)
    original = DGCNNSeg(k=5, emb_dims=32).to(device).eval()
    variant = DGCNNSegWithGraphPolicy(k=5, emb_dims=32).to(device).eval()
    variant.load_state_dict(original.state_dict(), strict=True)
    with torch.no_grad():
        expected, expected_emb = original(_x(device), return_embedding=True)
        actual, actual_emb = variant(_x(device), return_embedding=True)
        diagnosed, graphs = variant.forward_with_graphs(_x(device))
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual_emb, expected_emb, rtol=0, atol=0)
    torch.testing.assert_close(diagnosed, actual, rtol=0, atol=0)
    assert set(graphs) == {"layer1", "layer2", "layer3"}


@pytest.mark.parametrize("mode", GRAPH_MODES)
@pytest.mark.parametrize("device", DEVICES)
def test_parameters_shapes_and_gradients(mode, device):
    model = DGCNNSegWithGraphPolicy(k=5, emb_dims=32, graph_mode=mode, geometry_k=13).to(device)
    original = DGCNNSeg(k=5, emb_dims=32)
    assert set(model.state_dict()) == set(original.state_dict())
    assert count_parameters(model) == count_parameters(original)
    original.load_state_dict(model.state_dict(), strict=True)
    x = _x(device).requires_grad_()
    logits, emb = model(x, return_embedding=True)
    assert logits.shape == (2, 13, 32) and emb.shape == (2, 256, 32)
    F.cross_entropy(logits, torch.arange(64, device=device).view(2, 32) % 13).backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
    for name, parameter in model.named_parameters():
        assert parameter.grad is not None and torch.isfinite(parameter.grad).all(), name
        assert parameter.grad.abs().sum() > 0, name


@pytest.mark.parametrize("mode", GRAPH_MODES)
def test_policy_graphs_restrict_only_neighbor_selection(mode):
    model = DGCNNSegWithGraphPolicy(k=5, emb_dims=32, graph_mode=mode, geometry_k=13).eval()
    x = _x()
    with torch.no_grad():
        _, graphs = model.forward_with_graphs(x)
    xyz_graph = knn(x[:, :3], 5)
    assert torch.equal(graphs["layer1"], xyz_graph)
    if mode == "static_xyz":
        assert torch.equal(graphs["layer2"], xyz_graph)
        assert torch.equal(graphs["layer3"], xyz_graph)
    if mode == "geometry_limited":
        candidates = knn(x[:, :3], 13)
        for layer in ("layer2", "layer3"):
            assert (graphs[layer].unsqueeze(-1) == candidates.unsqueeze(-2)).any(-1).all()


def test_full_geometry_candidates_recover_dynamic_logits():
    torch.manual_seed(11)
    dynamic = DGCNNSegWithGraphPolicy(k=5, emb_dims=32).eval()
    constrained = DGCNNSegWithGraphPolicy(k=5, emb_dims=32, graph_mode="geometry_limited", geometry_k=32).eval()
    constrained.load_state_dict(dynamic.state_dict())
    with torch.no_grad():
        a, ga = dynamic.forward_with_graphs(_x())
        b, gb = constrained.forward_with_graphs(_x())
    for layer in ga:
        assert torch.equal(ga[layer].sort(-1)[0], gb[layer].sort(-1)[0])
    torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("mode", GRAPH_MODES)
@pytest.mark.parametrize("device", DEVICES)
def test_fixed_clean_graph_replay_and_corruption_keep_indices(mode, device):
    model = DGCNNSegWithGraphPolicy(k=5, emb_dims=32, graph_mode=mode, geometry_k=13).to(device).eval()
    x = _x(device)
    with torch.no_grad():
        normal, clean_graphs = model.forward_with_graphs(x)
        replay, replay_graphs = model.forward_with_graphs(x, graphs=clean_graphs)
        corrupted = x.clone()
        corrupted[:, 3:] = -corrupted[:, 3:]
        noisy, used_graphs = model.forward_with_graphs(corrupted, graphs=clean_graphs)
    torch.testing.assert_close(normal, replay, rtol=0, atol=0)
    assert not torch.equal(noisy, normal)
    for layer in clean_graphs:
        assert torch.equal(clean_graphs[layer], replay_graphs[layer])
        assert torch.equal(clean_graphs[layer], used_graphs[layer])


def test_fixed_graph_validation():
    model = DGCNNSegWithGraphPolicy(k=5, emb_dims=32).eval()
    x = _x()
    with torch.no_grad():
        _, graphs = model.forward_with_graphs(x)
    with pytest.raises(ValueError, match="exactly"):
        model.forward_with_graphs(x, {"layer1": graphs["layer1"]})
    with pytest.raises(ValueError, match="shape"):
        model.forward_with_graphs(x, {**graphs, "layer2": graphs["layer2"][..., :3]})
    with pytest.raises(ValueError, match="torch.long"):
        model.forward_with_graphs(x, {**graphs, "layer2": graphs["layer2"].float()})
    with pytest.raises(ValueError, match="out-of-range"):
        model.forward_with_graphs(x, {**graphs, "layer2": graphs["layer2"] + 32})


@pytest.mark.parametrize("mode", GRAPH_MODES)
def test_partial_overrides_preserve_normal_and_full_replay(mode):
    model = DGCNNSegWithGraphPolicy(k=5, emb_dims=32, graph_mode=mode, geometry_k=13).eval()
    x = _x()
    with torch.no_grad():
        expected, graphs = model.forward_with_graphs(x)
        for overrides in ({}, {"layer2": graphs["layer2"]}, graphs):
            actual, used = model.forward_with_graphs(x, graph_overrides=overrides)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            for layer in graphs:
                assert torch.equal(used[layer], graphs[layer])


def test_partial_g2_recomputes_g3_from_intervened_features():
    torch.manual_seed(17)
    model = DGCNNSegWithGraphPolicy(k=5, emb_dims=32).eval()
    clean = _x()
    noisy = clean.clone()
    noisy[:, 3:] *= -1
    with torch.no_grad():
        _, clean_graphs = model.forward_with_graphs(clean)
        _, noisy_graphs = model.forward_with_graphs(noisy)
        assert not torch.equal(clean_graphs["layer2"], noisy_graphs["layer2"])
        x2 = []
        handle = model.encoder.ec2.register_forward_hook(
            lambda module, inputs, output: x2.append(output.max(dim=-1)[0].clone()))
        try:
            adapted, graphs = model.forward_with_graphs(
                noisy, graph_overrides={"layer2": clean_graphs["layer2"]})
        finally:
            handle.remove()
        frozen, fixed = model.forward_with_graphs(noisy, graph_overrides={
            "layer2": clean_graphs["layer2"], "layer3": noisy_graphs["layer3"]})
    assert len(x2) == 1
    assert torch.equal(graphs["layer1"], noisy_graphs["layer1"])
    assert torch.equal(graphs["layer2"], clean_graphs["layer2"])
    assert torch.equal(graphs["layer3"], knn(x2[0], 5))
    assert not torch.equal(graphs["layer3"], noisy_graphs["layer3"])
    assert torch.equal(fixed["layer3"], noisy_graphs["layer3"])
    assert not torch.equal(adapted, frozen)


@pytest.mark.parametrize("mode", ("static_xyz", "geometry_limited"))
def test_partial_override_keeps_unspecified_graph_policy(mode):
    model = DGCNNSegWithGraphPolicy(k=5, emb_dims=32, graph_mode=mode, geometry_k=13).eval()
    x = _x()
    xyz_graph = knn(x[:, :3], 5)
    override = (xyz_graph + 1) % x.size(2)
    with torch.no_grad():
        _, graphs = model.forward_with_graphs(x, graph_overrides={"layer1": override})
    assert torch.equal(graphs["layer1"], override)
    for layer in ("layer2", "layer3"):
        if mode == "static_xyz":
            assert torch.equal(graphs[layer], xyz_graph)
        else:
            candidates = knn(x[:, :3], 13)
            assert (graphs[layer].unsqueeze(-1) == candidates.unsqueeze(-2)).any(-1).all()


def test_partial_graph_validation_and_exclusive_arguments():
    model = DGCNNSegWithGraphPolicy(k=5, emb_dims=32).eval()
    x = _x()
    graph = knn(x[:, :3], 5)
    cases = [([], "mapping"), ({"layer4": graph}, "only"),
             ({"layer2": graph[..., :3]}, "shape"), ({"layer2": []}, "shape"),
             ({"layer2": graph.float()}, "torch.long"),
             ({"layer2": graph.to("meta")}, "x.device"),
             ({"layer2": graph + 32}, "out-of-range"),
             ({"layer2": graph - 32}, "out-of-range")]
    for overrides, message in cases:
        with pytest.raises(ValueError, match=message):
            model.forward_with_graphs(x, graph_overrides=overrides)
    with pytest.raises(ValueError, match="not both"):
        model.forward_with_graphs(x, graphs={name: graph for name in ("layer1", "layer2", "layer3")},
                                  graph_overrides={})


def test_jaccard_excludes_self_and_marks_empty_union_undefined():
    clean = torch.tensor([[[0, 1], [1, 0], [2, 0]]])
    noisy = torch.tensor([[[0, 2], [0, 1], [0, 2]]])
    torch.testing.assert_close(nonself_neighbor_jaccard(clean, noisy), torch.tensor([[0., 1., 1.]]))
    only_self = torch.arange(3)[None, :, None]
    assert torch.isnan(nonself_neighbor_jaccard(only_self, only_self)).all()


def test_rejects_invalid_policy_and_candidate_sizes():
    with pytest.raises(ValueError, match="graph_mode"):
        DGCNNSegWithGraphPolicy(graph_mode="unknown")
    with pytest.raises(ValueError, match="geometry_k >= k"):
        DGCNNSegWithGraphPolicy(k=10, geometry_k=5, graph_mode="geometry_limited")
    with pytest.raises(ValueError, match="N >= geometry_k"):
        DGCNNSegWithGraphPolicy(k=5, geometry_k=64, graph_mode="geometry_limited")(_x())
    with pytest.raises(ValueError, match="N >= k"):
        DGCNNSegWithGraphPolicy(k=40)(_x())
    with pytest.raises(ValueError, match="positive integer"):
        DGCNNSegWithGraphPolicy(k=0)
    with pytest.raises(ValueError, match="XYZ"):
        DGCNNSegWithGraphPolicy(in_channels=2)
    with pytest.raises(ValueError, match="1 <= k <= M"):
        knn_in_candidates(_x(), knn(_x(), 5), 6)
    with pytest.raises(ValueError, match="shape"):
        knn_in_candidates(_x(), torch.zeros(2, 4, 5, dtype=torch.long), 3)
    with pytest.raises(ValueError, match="torch.long"):
        knn_in_candidates(_x(), torch.zeros(2, 32, 5), 3)
