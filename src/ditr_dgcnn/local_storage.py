"""Use byte-verified local mirrors while retaining canonical metadata identity."""
import hashlib
import json
import os
from pathlib import Path


def fingerprint(path):
    s=Path(path).stat()
    return [s.st_size,s.st_mtime_ns,s.st_ino]


def destination(source,local_root):
    key=hashlib.sha256(str(Path(source).resolve()).encode()).hexdigest()
    return Path(local_root)/'verified-mirrors'/key


def verified_root(source):
    local=os.environ.get('PIX2POINT_LOCAL_CACHE_ROOT')
    source=Path(source)
    if not local:return source
    folder=destination(source,local);proof=folder/'copy-proof.json'
    if not proof.is_file():return source
    try:
        record=json.loads(proof.read_text())
        if record.get('source')!=str(source.resolve()) or record.get('status')!='VERIFIED':return source
        for name,row in record['files'].items():
            if fingerprint(source/name)!=row['source_fingerprint']:return source
            if fingerprint(folder/name)!=row['local_fingerprint']:return source
        return folder
    except (OSError,ValueError,KeyError):return source
