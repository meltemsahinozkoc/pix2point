"""Evaluate a DGCNN with clean and corrupted neighbor indices from the same weights."""
import numpy as np
import torch

from models.graph_variants import nonself_neighbor_jaccard


def prediction(logits, n):
    if logits.shape[:2] != (1, 13) or logits.shape[2] < n or not torch.isfinite(logits).all():
        raise ValueError("Expected finite logits for all real points and 13 classes")
    # The Pointcept tester crops any padded points before softmax and argmax.
    return logits[0, :, :n].T.softmax(-1).argmax(-1).cpu().numpy().astype(np.uint8)


def check_logits(actual, reference):
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
    if not np.array_equal(prediction(actual, actual.shape[-1]), prediction(reference, reference.shape[-1])):
        raise ValueError("Graph-policy logits changed the original model's predictions")


def edge_changes(clean, noisy, labels):
    """Count added/removed non-self edges and those within the query's class."""
    query = torch.arange(len(labels), device=labels.device)[None, :, None]
    result = {}
    for name, edges, other in (("added", noisy, clean), ("removed", clean, noisy)):
        changed = (edges != query) & ~(edges.unsqueeze(-1) == other.unsqueeze(-2)).any(-1)
        query_labels = labels[None, :, None].expand_as(edges)
        same_class = changed & (labels[edges] == query_labels)
        result[name] = torch.bincount(query_labels[changed], minlength=13).tolist()
        result[name + "_same_class"] = torch.bincount(query_labels[same_class], minlength=13).tolist()
    return result


def graph_diagnostics(clean, noisy, labels):
    """Overlap and changed edges have a raw-point interpretation on unpadded fragments."""
    target = torch.as_tensor(labels, device=clean["layer1"].device)
    overlaps = {}
    for layer in clean:
        if torch.equal(clean[layer], noisy[layer]):
            # Identical k=20 sets have overlap exactly one, independent of reduction precision.
            overlaps[layer] = 1.0
        else:
            overlaps[layer] = nonself_neighbor_jaccard(clean[layer], noisy[layer]).double().mean().item()
    return dict(neighbor_overlap=overlaps, semantic_edge_changes={
        layer: edge_changes(clean[layer], noisy[layer], target) for layer in ("layer2", "layer3")
    })


def transitions(labels, predictions):
    counts = {}
    for left, right in (("CC", "NN"), ("NN", "NC"), ("NN", "CN")):
        before = predictions[left] == labels
        after = predictions[right] == labels
        counts[left + "_to_" + right] = {
            key: np.bincount(labels[mask], minlength=13).tolist()
            for key, mask in (("correct_to_correct", before & after), ("correct_to_wrong", before & ~after),
                              ("wrong_to_correct", ~before & after), ("wrong_to_wrong", ~before & ~after))
        }
    return counts


def replay(model, policy, clean, noisy, clean_state, n):
    """First letter selects RGB, second letter selects graphs (C=clean, N=noisy)."""
    cc, clean_graphs = clean_state
    nn, noisy_graphs = policy.forward_with_graphs(noisy)
    nc, replayed_clean = policy.forward_with_graphs(noisy, graphs=clean_graphs)
    cn, replayed_noisy = policy.forward_with_graphs(clean, graphs=noisy_graphs)
    check_logits(nn, model(noisy))
    if not torch.equal(clean_graphs["layer1"], noisy_graphs["layer1"]):
        raise ValueError("RGB changed the first XYZ graph")
    for layer in clean_graphs:
        if not (torch.equal(replayed_clean[layer], clean_graphs[layer])
                and torch.equal(replayed_noisy[layer], noisy_graphs[layer])):
            raise ValueError(f"Replay changed the supplied {layer} indices")
    logits = dict(CC=cc, NN=nn, NC=nc, CN=cn)
    if torch.equal(clean, noisy):
        for layer in clean_graphs:
            if not torch.equal(clean_graphs[layer], noisy_graphs[layer]):
                raise ValueError("Replaying identical inputs changed the graph")
        for value in logits.values():
            check_logits(value, cc)
    return {key: prediction(value, n) for key, value in logits.items()}, noisy_graphs
