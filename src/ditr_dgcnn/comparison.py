"""User-operated seed 0, labels25 Area-5 comparison. Preview is the default."""
import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from .final_config import CONDITIONS, ROOT
from .tracking import FORGE_PROJECT, destination, phase_identity, verify_existing_project

PATHS = {'source-root': 'S3DIS_CACHE_ROOT', 'teacher-index': 'ALIGNED_INDEX',
         'geometry-root': 'GEOMETRY_ROOT', 'split-manifest': 'S3DIS_SPLIT'}


def check_runtime(require_gpu=True):
    os.environ['WANDB_ERROR_REPORTING'] = 'false'
    from .final import initialize_runtime
    initialize_runtime()
    import torch
    import wandb
    if (torch.__version__ != '2.4.1+cu124' or torch.version.cuda != '12.4'
            or wandb.__version__ != '0.18.5'):
        raise RuntimeError('Expected pinned wandb 0.18.5 and torch 2.4.1+cu124')
    for module in ('scipy.linalg', 'torchvision', 'pandas', 'PIL.Image', 'torch_scatter',
                   'spconv.pytorch', 'flash_attn', 'pointops', 'timm'):
        importlib.import_module(module)
    if require_gpu and not torch.cuda.is_available():
        raise RuntimeError('Official jobs require a visible compatible CUDA device')
    return dict(python=sys.version.split()[0], torch=torch.__version__, cuda=torch.version.cuda,
                wandb=wandb.__version__, native_imports='PASS')


def jobs(arms, paths, output, split_sha, trusted_seal=None):
    base = [sys.executable, '-m', 'ditr_dgcnn.final']
    flags = ['--backbone', 'dgcnn', '--seed', '0', '--labels', '25']
    for flag, value in paths.items():
        if value:
            flags += ['--' + flag, str(value)]
    flags += ['--expected-split-sha256', split_sha]
    if trusted_seal:
        flags += ['--trusted-split-sha256', trusted_seal]
    rows = []
    for arm in arms:
        root = Path(output) / 'dgcnn' / arm / 'seed0'
        pre, supervised = root/'pretrain', root/'labels25'
        stages = [] if arm == 'scratch' else [('pretrain', pre, [])]
        encoder = [] if arm == 'scratch' else ['--encoder', str(pre/'model/encoder_last.pth')]
        stages += [('supervised', supervised, encoder), ('evaluate', supervised/'area5_benchmark',
                    ['--checkpoint', str(supervised/'model/model_best.pth'), '--confirm-benchmark'])]
        for phase, directory, extra in stages:
            common = [*flags, '--condition', arm]
            identity = phase_identity(dict(condition=arm, stage=phase, seed=0, budget=25,
                                           backbone='dgcnn', split_sha256=split_sha))
            rows.append(dict(**identity, output=str(directory),
                             preflight=[*base, 'preflight', '--stage', phase, *common],
                             execute=[*base, phase, *common, '--output', str(directory), *extra, '--execute']))
    # Validate each family of large arrays once before starting the selected arms.
    deep_arm = 'dino_geometry' if 'dino_geometry' in arms else None
    for row in rows:
        if ((row['phase']=='pretrain' and (deep_arm is None or row['arm']==deep_arm))
                or (row['phase']=='supervised' and row['arm']==arms[0])):
            row['preflight'].append('--deep')
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--arm', choices=['all', *CONDITIONS], default='all')
    modes = p.add_mutually_exclusive_group()
    for option in ('--dry-run', '--preflight', '--execute', '--runtime-only'):
        modes.add_argument(option, action='store_true')
    p.add_argument('--confirm-benchmark', action='store_true')
    args = p.parse_args(argv)
    if args.runtime_only:
        print(json.dumps(check_runtime(require_gpu=False), indent=2))
        return
    arms = list(CONDITIONS) if args.arm == 'all' else [args.arm]
    paths = {flag: os.getenv(key) for flag, key in PATHS.items()}
    output = os.getenv('FINAL_OUTPUT_ROOT')
    seal = os.getenv('PIX2POINT_TRUSTED_SPLIT_SHA256')
    need_dino = any(arm in ('dino_only', 'dino_geometry') for arm in arms)
    need_geometry = any(arm in ('geometry_only', 'dino_geometry') for arm in arms)
    required = {'source-root', 'split-manifest'}
    if need_dino or not seal:
        required.add('teacher-index')
    if need_geometry:
        required.add('geometry-root')
    errors = []
    target = None
    try:
        target = destination()
    except ValueError as error:
        errors.append(str(error))
    for flag in sorted(required):
        value = paths[flag]
        check = Path.is_file if flag in ('teacher-index','split-manifest') else Path.is_dir
        if not value or not check(Path(value)):
            errors.append(f'Missing {PATHS[flag]} ({flag})')
    if not output or not Path(output).is_absolute():
        errors.append('Set FINAL_OUTPUT_ROOT to an absolute output directory')
    else:
        ancestor = Path(output)
        while not ancestor.exists():
            ancestor = ancestor.parent
        if not ancestor.is_dir() or not os.access(ancestor, os.W_OK | os.X_OK):
            errors.append('FINAL_OUTPUT_ROOT needs a writable parent directory')
    preview = {k: v or ('$' + PATHS[k] if k in required else None) for k, v in paths.items()}
    from .protocol import sha256
    split_path = paths['split-manifest']
    preview_seal = seal or (sha256(split_path) if split_path and Path(split_path).is_file() else '<verified-manifest-sha256>')
    rows = jobs(arms, preview, output or '$FINAL_OUTPUT_ROOT', preview_seal, seal)
    if output:
        for row in rows:
            if Path(row['output']).exists():
                errors.append(f"Output already exists: {row['output']}")
    if not args.preflight and not args.execute:
        print(json.dumps(dict(mode='preview', workspace='idl-team48', project=FORGE_PROJECT, required_wandb_mode='online', tracking=target, blockers=errors, jobs=rows), indent=2))
        return
    if args.execute and not args.confirm_benchmark:
        p.error('Execution needs --confirm-benchmark for the selected Area-5 report')
    try:
        check_runtime()
    except (ImportError, OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        errors.append(f'Runtime: {error}')
    if errors:
        p.exit(2, '\n'.join(errors)+'\n')
    # Authenticate the manifest *before* pinning its exact bytes across child jobs.
    from .final_config import load_study, resolve, preflight, digest
    cfg = resolve(load_study(), 'scratch', 0, 25, 'dgcnn', 'supervised',
                  dict(source_root=paths['source-root'], teacher_index=paths['teacher-index'],
                       trusted_split_sha256=seal), paths['split-manifest'])
    if not isinstance(cfg['split'].get('protocol'), dict):
        p.error('Common Area-5 protocol required')
    receipt = preflight(cfg)
    if receipt['errors']:
        p.exit(2, '\n'.join(receipt['errors'])+'\n')
    rows = jobs(arms, paths, output, cfg['split_sha256'], seal)
    comparison = Path(output)/'seed0-labels25.json'
    code_sha = subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'], text=True).strip()
    provenance = dict(split_sha256=cfg['split_sha256'], code_sha=code_sha, tracking=target,
                      study_sha256=digest(cfg['study']))
    if comparison.exists() and json.loads(comparison.read_text()) != provenance:
        p.error('Output root belongs to a different comparison; select a fresh root')
    verify_existing_project(target)
    for row in rows:
        subprocess.run(row['preflight'], check=True)
    if args.execute:
        from .protocol import _publish
        _publish(comparison, provenance)
        for row in rows:
            subprocess.run(row['execute'], check=True)


if __name__ == '__main__':
    main()
