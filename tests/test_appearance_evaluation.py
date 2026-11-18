import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments" / "appearance"))
from conditions import GRAPH_CONDITIONS, apply_condition, conditions
from evaluate import confusion, score, select_fragments
from models.dgcnn import DGCNNSeg
from models.graph_variants import DGCNNSegWithGraphPolicy
from replay import check_logits, graph_diagnostics, prediction, replay, transitions


def test_corruptions_match_original_room_rng():
    xyz = np.arange(45, dtype=np.float32).reshape(-1, 3) / 9
    rgb = (np.arange(45).reshape(-1, 3) * 17 % 256).astype(np.uint8)
    # Reference values from the archived November evaluator on this fixture.
    expected = {
        "clean": "21a6cc6bec4b3befc33e", "gaussian_s005_n0": "6012ff5404e6fe007fe9",
        "gaussian_s010_n0": "f2b5df6144172600978c", "brightness_g070": "5db07adbccec00ed85d0",
        "channelgain_a040_n0": "d05e88f93093cf667755", "spatialshade_a040_n0": "3329433b3fed08c8124e",
    }
    specs = {c["id"]: c for c in conditions()}
    assert len(specs) == 21 and set(GRAPH_CONDITIONS) <= expected.keys()
    for name, digest in expected.items():
        shifted, _ = apply_condition("Area_1/foo", xyz, rgb, specs[name])
        assert hashlib.sha256(shifted.tobytes()).hexdigest().startswith(digest)


class Room(SimpleNamespace):
    def __len__(self):
        return len(self.labels)


def test_fragment_selection_preserves_and_checks_raw_ids():
    room = Room(labels=np.arange(9), rgb=np.arange(27, dtype=np.uint8).reshape(-1, 3))
    fragments = []
    for rows in ([8, 0, 3, 6], [1, 7, 5], [4, 2]):
        ids = torch.tensor(rows)
        features = np.hstack((np.zeros((len(ids), 3)), room.rgb[rows] / 255.)).astype(np.float32)
        fragments.append(dict(point_ids=ids, index=ids.clone(), feat=torch.from_numpy(features)))
    pack = dict(fragment_list=fragments, original_point_ids=np.arange(9), segment=room.labels.copy())
    selected, seen = select_fragments(pack, room, 4, smoke=True)
    assert [row[0] for row in selected] == [0, 2]
    assert set(np.flatnonzero(seen)) == {0, 2, 3, 4, 6, 8}
    assert select_fragments(pack, room, 4, smoke=False)[1].all()
    pack["fragment_list"] = fragments[:2]
    with pytest.raises(ValueError, match="missed original points"):
        select_fragments(pack, room, 4, smoke=False)
    pack["fragment_list"] = fragments + [fragments[0]]
    with pytest.raises(ValueError, match="repeated or changed"):
        select_fragments(pack, room, 4, smoke=False)


def test_graph_replay_matches_original_for_noisy_and_clean_inputs():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    args = dict(k=3, emb_dims=16)
    model = DGCNNSeg(**args).eval()
    policy = DGCNNSegWithGraphPolicy(**args).eval()
    policy.load_state_dict(model.state_dict(), strict=True)
    clean = torch.randn(1, 6, 12)
    with torch.inference_mode():
        clean_state = policy.forward_with_graphs(clean)
        check_logits(clean_state[0], model(clean))
        labels = np.arange(clean.shape[-1])
        values, graphs = replay(model, policy, clean, clean, clean_state, len(labels))
        assert all(np.array_equal(value, values["CC"]) for value in values.values())
        diagnostics = graph_diagnostics(clean_state[1], graphs, labels)
        assert set(diagnostics["neighbor_overlap"].values()) == {1.0}
        assert not any(diagnostics["semantic_edge_changes"]["layer2"]["added"])

        noisy = clean.clone()
        noisy[:, 3:] = torch.rand_like(noisy[:, 3:])
        values, _ = replay(model, policy, clean, noisy, clean_state, len(labels))
        assert np.array_equal(values["NN"], prediction(model(noisy), len(labels)))
        for counts in transitions(labels, values).values():
            assert sum(sum(v) for v in counts.values()) == len(labels)

        # The XYZ-layer sanity gate must detect a genuine change in the indices.
        wrong = {**clean_state[1], "layer1": clean_state[1]["layer1"].roll(1, dims=-1)}
        with pytest.raises(ValueError, match="first XYZ graph"):
            replay(model, policy, clean, noisy, (clean_state[0], wrong), len(labels))


def test_miou_pools_all_counted_points_and_excludes_padding():
    seen = np.array([True, True, False])
    a = confusion(np.array([0, 0, 8]), np.array([0, 1, 255], np.uint8), seen)
    b = confusion(np.array([1, 1, 0]), np.array([1, 1, 255], np.uint8), seen)
    pooled = score(a + b)
    assert pooled["point_accuracy"] == .75
    assert pooled["miou13"] == pytest.approx((.5 + 2/3) / 13)
    assert not np.isclose(pooled["miou13"], (score(a)["miou13"] + score(b)["miou13"]) / 2)
    with pytest.raises(ValueError, match="coverage"):
        confusion(np.array([1, 1, 0]), np.array([1, 1, 0], np.uint8), seen)
