"""Durable, digest-checked training snapshots and local run ownership."""
from contextlib import contextmanager
import fcntl
import json
import os
import random
import tempfile

import numpy as np
import torch

from .cache import sha256


def _sync_directory(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_write(path, write, *, binary=False):
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix='.saving-', delete=False,
                                     mode='wb' if binary else 'w') as output:
        temporary = path.parent / os.path.basename(output.name)
        try:
            write(output)
            output.flush()
            os.fsync(output.fileno())
            output.close()
            temporary.replace(path)
            _sync_directory(path.parent)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, data):
    atomic_write(path, lambda out: out.write(json.dumps(data, indent=2) + '\n'))


def random_state(device):
    name, keys, position, cached, value = np.random.get_state()
    return dict(torch=torch.get_rng_state(), python=random.getstate(),
                numpy=(name, keys.tolist(), position, cached, value),
                cuda=torch.cuda.get_rng_state(device) if device.type == 'cuda' else None)


def restore_random_state(state, device):
    torch.set_rng_state(state['torch'])
    random.setstate(state['python'])
    name, keys, position, cached, value = state['numpy']
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, cached, value))
    if device.type == 'cuda':
        torch.cuda.set_rng_state(state['cuda'], device)


def snapshot(directory, arm, contract, progress, model, optimizer, scheduler, device):
    pointer = directory / 'state.json'
    old = json.loads(pointer.read_text()) if pointer.exists() else None
    slot = 1 - old['slot'] if old else 0
    target = directory / f'resume-{slot}.pth'
    payload = dict(arm=arm, contract=contract, progress=progress, model=model.state_dict(),
                   optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(), rng=random_state(device))
    atomic_write(target, lambda out: torch.save(payload, out), binary=True)
    write_json(pointer, dict(arm=arm, status='running', slot=slot, sha256=sha256(target),
                             updates=progress['updates'], epoch=progress['epoch'], next_sample=progress['next_sample']))


def read_snapshot(directory, arm, contract):
    pointer = directory / 'state.json'
    if not pointer.exists():
        return None
    state = json.loads(pointer.read_text())
    if state['arm'] != arm or state['status'] not in ('running', 'complete') or state['slot'] not in (0, 1):
        raise ValueError('Invalid arm state pointer')
    path = directory / f"resume-{state['slot']}.pth"
    with path.open('rb') as data:
        if sha256(path) != state['sha256']:
            raise ValueError('Resume checkpoint digest differs')
        payload = torch.load(data, weights_only=True, map_location='cpu')
    progress = payload['progress']
    if (payload['arm'] != arm or payload['contract'] != contract
            or any(progress[key] != state[key] for key in ('updates', 'epoch', 'next_sample'))):
        raise ValueError('Resume identity differs from the original arm, settings or sampler state')
    return payload, state


@contextmanager
def run_lock(output):
    with (output / '.run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError('Another process owns this paired run') from error
        yield
