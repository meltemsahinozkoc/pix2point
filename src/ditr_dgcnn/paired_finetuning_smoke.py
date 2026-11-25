"""Bounded paired fixture using the released weights and synthetic training points."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import torch

from aligned_data.rooms import prepare_room
from .cache import sha256 as file_sha256
from .finetuning_data import SOURCE_ARRAYS, TrainingBlocks, build_geometry
from .surface_normal_finetuning import Settings, initialize_models, make_batch, run_pair, tensor_digest, write_receipt
from .geometry import NormalSettings
from .objectives import normal_loss


def _fixture(root):
    rooms = ('Area_1/office_1', 'Area_2/office_1')
    axis = np.linspace(0, .12, 7)
    u, v = (grid.ravel() for grid in np.meshgrid(axis, axis))
    records = {}
    for room, xy in zip(rooms, ((u, v, np.zeros_like(u)), (np.zeros_like(u), u, v))):
        annotations = root / 'raw' / room / 'Annotations'
        annotations.mkdir(parents=True)
        plane = np.column_stack(xy)
        rows = np.column_stack((plane, np.tile([64, 128, 255], (len(plane), 1))))
        np.savetxt(annotations / 'floor_1.txt', rows[:28], fmt='%.5f')
        np.savetxt(annotations / 'wall_1.txt', rows[28:], fmt='%.5f')
        target = prepare_room(root / 'raw', room, root / 'source' / room)
        records[room] = dict(num_points=len(plane), cache_sha256={name: file_sha256(target / name)
                                                               for name in SOURCE_ARRAYS})
    return records


def _forward_shapes(model, xyzrgb):
    sizes = {'model_xyzrgb': list(xyzrgb.shape)}
    encoder = model.student.encoder
    layers = dict(edgeconv1=encoder.ec1, edgeconv2=encoder.ec2, edgeconv3=encoder.ec3,
                  global_projection=encoder.glob, point_embedding=encoder,
                  semantic_head=model.student.classifier, normal_head=model.normal_head)

    def shape_hook(name):
        def record(module, inputs, output):
            sizes[name] = dict(input=list(inputs[0].shape), output=list(output.shape))
        return record

    hooks = [layer.register_forward_hook(shape_hook(name)) for name, layer in layers.items()]
    hooks.append(encoder.head.register_forward_pre_hook(
        lambda _, inputs: sizes.update(global_local_concat=list(inputs[0].shape))))
    try:
        with torch.no_grad():
            output = model.train()(xyzrgb)
        if any(not torch.isfinite(tensor).all() for tensor in output.values()):
            raise RuntimeError('Fixture forward produced nonfinite outputs')
    finally:
        for hook in hooks:
            hook.remove()
    return sizes


def smoke_pair(release, output, device_name):
    settings_doc = dict(seed=0, epochs=1, checkpoint_rule='fixed_last', samples_per_room=1, batch_size=2,
                        points_per_block=32, block_size_m=1.5, voxel_size_m=0., learning_rate=1e-4,
                        min_learning_rate=1e-5, weight_decay=1e-4, dropout=.5,
                        normal_loss_weight=.2, normal_head_widths=[], normal_settings=asdict(NormalSettings()))
    settings = Settings.parse(settings_doc)
    settings_sha = sha256(json.dumps(settings_doc, sort_keys=True).encode()).hexdigest()
    torch.set_num_threads(1)
    device = torch.device(device_name)
    started = perf_counter()
    probes = {}
    with tempfile.TemporaryDirectory(prefix='pix2point-synthetic-') as tmp:
        root = Path(tmp)
        records = _fixture(root)
        build_geometry(root / 'source', root / 'geometry', records, settings.normal_settings)
        blocks = TrainingBlocks(root / 'source', root / 'geometry', records, settings)
        x, _, target, valid, rooms, ids = make_batch(blocks, tuple(records), 0, 0, 2, device)
        for index, (room, point_ids) in enumerate(zip(rooms, ids)):
            cache = blocks.targets[room]
            np.testing.assert_array_equal(target[index].cpu(), cache.normals[point_ids])
            np.testing.assert_array_equal(valid[index].cpu(), cache.valid[point_ids])
            np.testing.assert_allclose(x[index, 3:].T.cpu(), blocks.rooms[room].rgb[point_ids] / 255.)
        model = initialize_models(release, settings)['normals'].to(device)
        probes['forward_shapes'] = _forward_shapes(model, x)
        del model

        def probe(arm, model, prediction, geometry):
            probes[f'{arm}_initial_train_logits_sha256'] = tensor_digest(prediction['segmentation'])
            if geometry is not None:
                tensor = prediction['normals'].transpose(1, 2).reshape(-1, 3)
                flipped = normal_loss(tensor, -target.reshape(-1, 3), valid.reshape(-1))
                empty = normal_loss(tensor, target.reshape(-1, 3), torch.zeros_like(valid).reshape(-1))
                if not torch.equal(geometry, flipped) or empty.item() != 0:
                    raise RuntimeError('Normal loss failed sign invariance or the empty-mask rule')
                gradients = torch.autograd.grad(geometry, tuple(model.student.encoder.parameters()), retain_graph=True)
                magnitude = float(torch.linalg.vector_norm(torch.stack([g.float().norm() for g in gradients])))
                if not np.isfinite(magnitude) or magnitude <= 0:
                    raise RuntimeError('Normal-only gradient did not reach the shared encoder')
                probes.update(normal_gradient_norm=magnitude, sign_invariance=True, empty_normal_mask_zero=True)

        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats()
        receipt = run_pair(release, blocks, settings, settings_sha, device, output, fixture_probe=probe)
        if probes['baseline_initial_train_logits_sha256'] != probes['normals_initial_train_logits_sha256']:
            raise RuntimeError('Training-mode starting logits differ')
        probes['sampled_targets_match_original_ids'] = True
        if device.type == 'cuda':
            probes['torch_peak_allocated_bytes'] = torch.cuda.max_memory_allocated()
    receipt.update(fixture_settings=settings_doc, probes=probes, wall_seconds=perf_counter() - started)
    write_receipt(output / 'receipt.json', receipt)
    return receipt
