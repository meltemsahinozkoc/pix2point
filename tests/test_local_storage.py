import hashlib
import json
from pathlib import Path
import shutil
import numpy as np
import pytest
from ditr_dgcnn.local_storage import destination,fingerprint,verified_root


def mirror(source,local):
    out=destination(source,local);out.mkdir(parents=True)
    files={}
    for path in source.iterdir():
        if not path.is_file():continue
        shutil.copyfile(path,out/path.name)
        files[path.name]=dict(source_fingerprint=fingerprint(path),local_fingerprint=fingerprint(out/path.name),
            sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (out/'copy-proof.json').write_text(json.dumps(dict(status='VERIFIED',source=str(source.resolve()),files=files)))
    return out


def test_missing_or_changed_mirror_never_replaces_canonical(tmp_path,monkeypatch):
    source=tmp_path/'source';source.mkdir();(source/'x').write_bytes(b'original')
    local=tmp_path/'local';monkeypatch.setenv('PIX2POINT_LOCAL_CACHE_ROOT',str(local))
    assert verified_root(source)==source
    out=mirror(source,local);assert verified_root(source)==out
    (out/'x').write_bytes(b'changed')
    assert verified_root(source)==source


def test_changed_source_invalidates_local_receipt(tmp_path,monkeypatch):
    source=tmp_path/'source';source.mkdir();(source/'x').write_bytes(b'original')
    local=tmp_path/'local';monkeypatch.setenv('PIX2POINT_LOCAL_CACHE_ROOT',str(local))
    out=mirror(source,local);assert verified_root(source)==out
    (source/'x').write_bytes(b'changed')
    assert verified_root(source)==source


def test_dense_gather_identical_with_local_mirror(tmp_path,monkeypatch):
    from test_cached_ditr_data import write_room,write_teacher
    from ditr_dgcnn.cache import AlignedTeacherCache
    source=write_room(tmp_path/'data','Area_3/office_1')
    teacher=write_teacher(tmp_path/'teacher',source,'Area_3/office_1')
    reference=AlignedTeacherCache(teacher,room_cache=source);reference.validate_artifacts()
    ids=np.array([2,7,1,7,0])
    expected=reference.gather(ids)
    local=tmp_path/'local';mirror(source,local);out=mirror(teacher,local)
    monkeypatch.setenv('PIX2POINT_LOCAL_CACHE_ROOT',str(local))
    actual=AlignedTeacherCache(teacher,room_cache=verified_root(source));actual.validate_artifacts()
    assert actual.array_root==out
    for key,value in actual.gather(ids).items():np.testing.assert_array_equal(value,expected[key])
    # Changed original data still fails full provenance validation.
    xyz=np.load(source/'xyz.npy');xyz[0,0]+=1;np.save(source/'xyz.npy',xyz)
    with pytest.raises(ValueError,match='SHA256 mismatch'):
        AlignedTeacherCache(teacher,room_cache=verified_root(source))
