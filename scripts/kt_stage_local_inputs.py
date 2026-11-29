"""Prestage immutable inputs to the GPU host's disk, with full SHA256 checks."""
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import time
from aligned_data.config import write_json
from ditr_dgcnn.local_storage import destination,fingerprint

ROOT=Path('/home/work/minki/pix2point_data/full-main61549c9')
LOCAL=Path('/home/work/pix2point_local_cache_61549c9')
LOG=Path(__file__).resolve().parents[1]/'logs'
COPY_BYTES_PER_SECOND=32*2**20


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for b in iter(lambda:stream.read(8*2**20),b''):h.update(b)
    return h.hexdigest()


def copy_verified(source,hashes):
    out=destination(source,LOCAL);out.mkdir(parents=True,exist_ok=True)
    proof=out/'copy-proof.json'
    if proof.exists():
        old=json.loads(proof.read_text())
        if (old.get('source')==str(source.resolve()) and set(old['files'])==set(hashes)
                and all(fingerprint(source/n)==r['source_fingerprint'] and fingerprint(out/n)==r['local_fingerprint']
                        and r['sha256']==hashes[n] for n,r in old['files'].items())):return False
        raise ValueError(f'Existing local mirror changed: {source}')
    records={}
    for name,expected in hashes.items():
        src=source/name;target=out/name;before=fingerprint(src)
        if shutil.disk_usage(LOCAL).free < src.stat().st_size+150*2**30:
            raise RuntimeError('Local disk reserve reached; canonical inputs remain usable')
        if target.exists():
            if digest(target)!=expected:raise ValueError(f'Incomplete local artifact differs: {target}')
        else:
            temporary=out/(name+'.copying')
            with src.open('rb') as reader,temporary.open('wb') as writer:
                h=hashlib.sha256();started=time.monotonic();copied=0
                for chunk in iter(lambda:reader.read(8*2**20),b''):
                    writer.write(chunk);h.update(chunk);copied+=len(chunk)
                    delay=copied/COPY_BYTES_PER_SECOND-(time.monotonic()-started)
                    if delay>0:time.sleep(delay)
            if h.hexdigest()!=expected:raise ValueError(f'Copy hash mismatch: {src}')
            temporary.rename(target)
        if fingerprint(src)!=before:raise ValueError(f'Input changed during local copy: {src}')
        records[name]=dict(sha256=expected,source_fingerprint=before,local_fingerprint=fingerprint(target))
    write_json(proof,dict(status='VERIFIED',source=str(source.resolve()),files=records))
    return True


def main():
    LOCAL.mkdir(parents=True,exist_ok=True)
    lock=(LOCAL/'stage.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    progress={'source_rooms':0,'teacher_rooms':{},'bytes':0}
    rooms=sorted((ROOT/'room_arrays').glob('Area_*/*/metadata.json'))
    for meta in rooms:
        hashes=json.loads(meta.read_text())['cache_sha256'];hashes=dict(hashes,**{'metadata.json':digest(meta)})
        copy_verified(meta.parent,hashes);progress['source_rooms']+=1
        write_json(LOG/'local-input-staging.json',progress)
    # Existing baseline/random processes retain their open NFS mappings. Stage
    # the four upcoming distillation policies, plus common supervised sources.
    methods=('consistency','bilinear','patch_reliability','joint')
    while True:
        complete=True
        for method in methods:
            count=0
            for proof in sorted((ROOT/'teacher'/method).glob('Area_*/*/verification.json')):
                source=proof.parent;meta=source/'metadata.json';expected=json.loads(proof.read_text())
                if expected.get('status')!='PASS' or expected['metadata_sha256']!=digest(meta):
                    raise ValueError(f'Unverified source teacher: {source}')
                hashes=dict(json.loads(meta.read_text())['artifact_sha256'])
                hashes.update({'metadata.json':digest(meta),'verification.json':digest(proof)})
                changed=copy_verified(source,hashes);count+=1
                if changed:print(json.dumps(dict(stage='local-teacher-room',method=method,room=source.name)),flush=True)
                progress['teacher_rooms'][method]=count
                write_json(LOG/'local-input-staging.json',progress)
            if count!=267:complete=False
        if complete:break
        time.sleep(60)
    print('LOCAL_INPUT_STAGING_COMPLETE',flush=True)


if __name__=='__main__':main()
