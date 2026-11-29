#!/usr/bin/env bash
# Prepare isolated KT runtimes without modifying the existing HW3 environment.
set -euo pipefail
work=/home/work/minki/pix2point_full_work
repo=/home/work/minki/pix2point_full_s3dis
base=/home/work/minki/envs/hw3_nmt_py311/bin/python
mkdir -p "$work/downloads" "$work/envs" "$repo/logs"
export PIP_DISABLE_PIP_VERSION_CHECK=1 UV_HTTP_TIMEOUT=120 MAX_JOBS=4
export TORCH_CUDA_ARCH_LIST=8.0 CUDA_HOME="$work/cuda-12.4" FLASH_ATTENTION_FORCE_BUILD=TRUE
export PATH="$work/envs/tools/bin:$CUDA_HOME/bin:$PATH"
if [[ ! -x "$work/envs/tools/bin/uv" ]]; then
  "$base" -m venv "$work/envs/tools"
  "$work/envs/tools/bin/python" -m pip install uv==0.9.5
fi
# Explicit IPv4 avoids this host's intermittently unreachable IPv6 wheel routes.
for spec in 'torch 2.4.1' 'torchvision 0.19.1'; do
  read -r package version <<< "$spec"
  filename="${package}-${version}+cu124-cp311-cp311-linux_x86_64.whl"
  if [[ ! -f "$work/downloads/$filename" ]]; then
    curl -4 --fail --location --retry 8 --retry-delay 3 --connect-timeout 20 \
      --speed-limit 1024 --speed-time 120 --continue-at - \
      "https://download.pytorch.org/whl/cu124/${package}-${version}%2Bcu124-cp311-cp311-linux_x86_64.whl" \
      -o "$work/downloads/$filename.part"
    "$base" - "$work/src/ditr/uv.lock" "$work/downloads/$filename.part" "$filename" <<'PY'
import hashlib, pathlib, sys, tomllib
lock=tomllib.loads(pathlib.Path(sys.argv[1]).read_text())
match=[w for p in lock['package'] for w in p.get('wheels', [])
       if w['url'].split('/')[-1].replace('%2B','+') == sys.argv[3]]
if len(match)!=1:
    raise SystemExit('Expected exactly one pinned wheel hash')
digest=hashlib.file_digest(open(sys.argv[2], 'rb'), 'sha256').hexdigest()
if match[0]['hash'] != 'sha256:'+digest:
    raise SystemExit('Pinned wheel hash mismatch')
PY
    mv -- "$work/downloads/$filename.part" "$work/downloads/$filename"
  fi
done
# Construct a user-local compiler from official NVIDIA CUDA 12.4 packages.
"$base" - "$work" <<'PY'
import hashlib,json,pathlib,subprocess,sys,tarfile
root=pathlib.Path(sys.argv[1]); dest=root/'cuda-12.4'; dest.mkdir(exist_ok=True)
metadata=root/'downloads/cuda124-repodata.json'
url='https://conda.anaconda.org/nvidia/label/cuda-12.4.1/linux-64/'
if not metadata.exists():
    subprocess.run(['curl','-4','--fail','-L','--retry','5',url+'repodata.json','-o',str(metadata)],check=True)
records=json.loads(metadata.read_text())['packages']
for name in ('cuda-nvcc','cuda-cudart','cuda-cudart-dev','cuda-cudart-static','cuda-cccl'):
    matches=[(k,v) for k,v in records.items() if v['name']==name]
    if len(matches)!=1: raise RuntimeError(f'Ambiguous CUDA package {name}')
    filename,record=matches[0]; archive=root/'downloads'/filename
    if not archive.exists():
        subprocess.run(['curl','-4','--fail','-L','--retry','5',url+filename,'-o',str(archive)],check=True)
    if hashlib.file_digest(archive.open('rb'),'sha256').hexdigest()!=record['sha256']:
        raise RuntimeError(f'CUDA package hash mismatch: {name}')
    with tarfile.open(archive) as tf:
        members=[m for m in tf.getmembers() if not m.name.startswith('info/')]
        if any(not (dest/m.name).resolve().is_relative_to(dest.resolve()) for m in members):
            raise RuntimeError('CUDA package path escapes destination')
        tf.extractall(dest,members=members)
    print('CUDA_PACKAGE_READY',name,record['version'],flush=True)
PY
"$CUDA_HOME/bin/nvcc" --version
if [[ ! -x "$work/envs/train/bin/python" ]]; then
  "$base" -m venv "$work/envs/train"
fi
# Both environments use the same locally verified wheels; uv fills locked deps.
uv pip install --python "$work/envs/prep/bin/python" \
  "$work/downloads/torch-2.4.1+cu124-cp311-cp311-linux_x86_64.whl" \
  "$work/downloads/torchvision-0.19.1+cu124-cp311-cp311-linux_x86_64.whl" 'numpy<2' Pillow
touch "$work/envs/prep/INSTALL_COMPLETE"
uv pip install --python "$work/envs/train/bin/python" \
  "$work/downloads/torch-2.4.1+cu124-cp311-cp311-linux_x86_64.whl" \
  "$work/downloads/torchvision-0.19.1+cu124-cp311-cp311-linux_x86_64.whl" \
  setuptools==75.3.0 wheel packaging ninja 'numpy<2'
export UV_PROJECT_ENVIRONMENT="$work/envs/train"
until [[ -f "$work/downloads/compiled-pyg/build-complete.json" ]]; do
  if [[ -f "$work/downloads/compiled-pyg/build-error.json" ]]; then
    cat "$work/downloads/compiled-pyg/build-error.json"; exit 1
  fi
  sleep 15
done
# Keep upstream source and its lock untouched. This installation-only overlay
# redirects the blocked R2 wheel host; wheel versions and SHA256 stay identical.
"$base" - "$work" <<'PY'
import hashlib,json,pathlib,re,tomllib,urllib.parse
root=pathlib.Path(__import__('sys').argv[1]); source=root/'src/ditr'; overlay=root/'install-ditr'
overlay.mkdir(exist_ok=True)
for name in ('pyproject.toml','uv.lock','README.md'):
    text=(source/name).read_text()
    (overlay/name).write_text(text.replace('https://download-r2.pytorch.org/', 'https://download.pytorch.org/'))
build=json.loads((root/'downloads/compiled-pyg/build-complete.json').read_text())
compiled={row['package']:row for row in build['packages']}
text=(overlay/'uv.lock').read_text()
original=tomllib.loads(text)
rewrites=[]
for package in original['package']:
    name=package['name']
    if name not in {'torch','torchvision',*compiled}:continue
    for wheel in package.get('wheels',[]):
        if not wheel['url'].endswith('-cp311-cp311-linux_x86_64.whl'):continue
        if name in compiled:
            local=pathlib.Path(compiled[name]['wheel'])
        else:
            local=root/'downloads'/urllib.parse.unquote(wheel['url'].split('/')[-1])
        digest=hashlib.sha256(local.read_bytes()).hexdigest()
        if name not in compiled and wheel['hash']!='sha256:'+digest:
            raise RuntimeError('Official torch wheel hash mismatch')
        relative=local.relative_to(root/'downloads').as_posix()
        url='http://127.0.0.1:18765/'+urllib.parse.quote(relative)
        lines=[]
        for line in text.splitlines():
            if wheel['url'] in line:
                line=line.replace(wheel['url'],url)
                if wheel.get('hash'):
                    line=line.replace(wheel['hash'],'sha256:'+digest)
                else:
                    line=line.replace(' }',', hash = "sha256:'+digest+'" }')
                if 'size = ' in line:
                    line=re.sub(r'size = [0-9]+','size = '+str(local.stat().st_size),line)
                else:
                    line=line.replace(' }',', size = '+str(local.stat().st_size)+' }')
            lines.append(line)
        text='\n'.join(lines)+'\n'
        rewrites.append(dict(package=name,official_wheel_sha256=wheel.get('hash'),
            installed_wheel_sha256=digest,local_url=url))
(overlay/'uv.lock').write_text(text)
if not (overlay/'libs').exists(): (overlay/'libs').symlink_to(source/'libs',target_is_directory=True)
include=root/'cuda-12.4/include'
site=root/'envs/prep/lib/python3.11/site-packages/nvidia'
for directory in sorted(site.glob('*/include')):
    for path in directory.iterdir():
        target=include/path.name
        if not target.exists() and not target.is_symlink(): target.symlink_to(path,target_is_directory=path.is_dir())
(overlay/'source-lock.json').write_text(json.dumps(dict(
    official_lock_sha256=hashlib.sha256((source/'uv.lock').read_bytes()).hexdigest(),
    transport_rewrite='loopback wheel mirror; torch hashes preserved; PyG built from official sdists',
    wheels=rewrites,compiled_pyg=build))+'\n')
PY
uv sync --locked --project "$work/install-ditr" --python "$base" \
  --inexact --no-build-isolation-package pointops --no-build-isolation-package flash-attn
uv pip install --python "$work/envs/train/bin/python" --no-deps -e "$repo"
uv pip install --python "$work/envs/train/bin/python" 'numpy<2' 'pandas<3'
PYTHONPATH="$repo/src:$work/src/ditr" bash "$repo/scripts/setup_cached_dgcnn.sh" \
  --ditr-root "$work/src/ditr" --python "$work/envs/train/bin/python"
touch "$work/envs/train/INSTALL_COMPLETE"
echo FULL_RUNTIME_SETUP_COMPLETE
