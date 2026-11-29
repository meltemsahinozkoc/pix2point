"""Build the pinned PyG releases when their binary CDN cannot be reached.

Only the version suffix records the actual torch/CUDA ABI; implementation source
comes from hash-checked official PyPI sdists. Both original and built artifact
identities are retained in a machine-readable installation receipt.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tarfile
import urllib.request
import zipfile

WORK=Path('/home/work/minki/pix2point_full_work')
OUT=WORK/'downloads/compiled-pyg'
PYTHON=WORK/'envs/train/bin/python'


def build(spec):
    name,version=spec
    meta=json.load(urllib.request.urlopen(f'https://pypi.org/pypi/{name}/{version}/json',timeout=30))
    files=[f for f in meta['urls'] if f['packagetype']=='sdist']
    if len(files)!=1:raise RuntimeError('Ambiguous official source archive')
    record=files[0]
    archive=OUT/record['filename']
    if not archive.exists():urllib.request.urlretrieve(record['url'],archive)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    if digest!=record['digests']['sha256']:raise RuntimeError('Official sdist SHA256 mismatch')
    folder=OUT/'source'/name
    folder.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive) as tf:
        if any(not (folder/m.name).resolve().is_relative_to(folder.resolve()) for m in tf.getmembers()):
            raise RuntimeError('Source archive path escapes build root')
        tf.extractall(folder)
    sources=[p for p in folder.iterdir() if p.is_dir()]
    if len(sources)!=1:raise RuntimeError('Ambiguous extracted source')
    source=sources[0]
    # Official PyG ABI suffix, with no changes to operator implementations.
    init=source/name.replace('-','_')/'__init__.py'
    text=init.read_text()
    tagged=version+'+pt24cu124'
    count=text.count("__version__ = '"+version+"'")+text.count('__version__ = "'+version+'"')
    if count!=1:raise RuntimeError('Unexpected upstream version declaration')
    text=text.replace("__version__ = '"+version+"'", "__version__ = '"+tagged+"'")
    text=text.replace('__version__ = "'+version+'"','__version__ = "'+tagged+'"')
    init.write_text(text)
    log=OUT/(name+'.log')
    public=list(OUT.glob(name.replace('-','_')+'-'+version+'-*.whl'))
    if not public:
        with log.open('w') as stream:
            subprocess.run([str(PYTHON),'-m','pip','wheel','--no-deps','--no-build-isolation',
                '--no-cache-dir','--wheel-dir',str(OUT),str(source)],stdout=stream,stderr=subprocess.STDOUT,check=True)
        public=list(OUT.glob(name.replace('-','_')+'-'+version+'-*.whl'))
    wheels=list(OUT.glob(name.replace('-','_')+'-'+tagged+'-*.whl'))
    if not wheels and len(public)==1:
        # These setup.py files declare their own version; normalize wheel metadata
        # without recompiling or changing any compiled operator bytes.
        unpacked=OUT/'repack'/name
        unpacked.mkdir(parents=True,exist_ok=True)
        with zipfile.ZipFile(public[0]) as archive:archive.extractall(unpacked)
        infos=list(unpacked.glob('*.dist-info'))
        if len(infos)!=1:raise RuntimeError('Ambiguous wheel metadata')
        info=infos[0]
        metadata=info/'METADATA'
        text=metadata.read_text().replace('Version: '+version+'\n','Version: '+tagged+'\n',1)
        metadata.write_text(text)
        info.rename(info.with_name(info.name.replace('-'+version+'.dist-info','-'+tagged+'.dist-info')))
        subprocess.run([str(PYTHON),'-m','wheel','pack',str(unpacked),'--dest-dir',str(OUT)],check=True)
        wheels=list(OUT.glob(name.replace('-','_')+'-'+tagged+'-*.whl'))
    if len(wheels)!=1:raise RuntimeError('Missing/ambiguous compiled wheel')
    wheel=wheels[0]
    result=dict(package=name,version=tagged,source_url=record['url'],source_sha256=digest,
        wheel=str(wheel),wheel_sha256=hashlib.sha256(wheel.read_bytes()).hexdigest(),
        source_patch='version suffix only; operator implementation unchanged')
    print(json.dumps(dict(stage='compiled-pyg',**result)),flush=True)
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    os.environ.update(CUDA_HOME=str(WORK/'cuda-12.4'),FORCE_CUDA='1',TORCH_CUDA_ARCH_LIST='8.0',
        MAX_JOBS='3',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    os.environ['PATH']=str(WORK/'cuda-12.4/bin')+':'+os.environ['PATH']
    subprocess.run([str(WORK/'envs/tools/bin/uv'),'pip','install','--python',str(PYTHON),
                    'setuptools==75.3.0','wheel','ninja'],check=True)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            rows=list(pool.map(build,[('torch-cluster','1.6.3'),('torch-scatter','2.1.2'),('torch-sparse','0.6.18')]))
        (OUT/'build-complete.json').write_text(json.dumps(dict(status='COMPLETE',packages=rows),indent=2)+'\n')
    except BaseException as error:
        (OUT/'build-error.json').write_text(json.dumps(dict(error=repr(error)))+'\n')
        raise


if __name__=='__main__':main()
