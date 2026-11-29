import importlib.util
import json
from pathlib import Path
import sys


def module():
    root=Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'scripts'))
    spec=importlib.util.spec_from_file_location('publish_large',root/'scripts/kt_publish_large_gpu.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_no_publication_when_live_cpu_can_already_be_writing_target():
    m=module()
    assert not m.may_publish('patch_reliability',{'random','consistency','bilinear'},True)
    assert not m.may_publish('joint',{'random','consistency','bilinear','patch_reliability'},True)
    assert m.may_publish('joint',{'random','consistency','bilinear'},True)
    assert m.may_publish('patch_reliability',{'random','consistency'},True)
    assert m.may_publish('joint',{'random','consistency','patch_reliability'},True)
    assert m.may_publish('joint',set(m.METHODS),False)


def test_rebase_changes_location_and_proof_but_preserves_policy_and_arrays(tmp_path):
    m=module();staging=tmp_path/'staged';staging.mkdir();destination=tmp_path/'final'
    policy={'policy':'unchanged'};artifacts={'features.npy':'same-array-hash'}
    meta={'config':{'output_root':str(staging),'sampling':'all-points'},
          'patch_alignment':policy,'artifact_sha256':artifacts}
    (staging/'metadata.json').write_text(json.dumps(meta))
    (staging/'verification.json').write_text(json.dumps({'status':'PASS','independent_points':128}))
    m.rebase(staging,destination)
    result=json.loads((staging/'metadata.json').read_text());proof=json.loads((staging/'verification.json').read_text())
    assert result['config']['output_root']==str(destination.resolve())
    assert result['patch_alignment']==policy and result['artifact_sha256']==artifacts
    assert result['config_sha256']==m.object_sha256(result['config'])
    assert proof['metadata_sha256']==m.sha256(staging/'metadata.json')
    assert proof['independent_points']==128


def test_owner_is_resumed_even_if_publication_raises(tmp_path):
    import subprocess
    import pytest
    m=module();script=tmp_path/'kt_large_variants.py';script.write_text('import time;time.sleep(30)')
    process=subprocess.Popen([sys.executable,str(script)])
    try:
        expected=m.identity(process.pid)
        with pytest.raises(ValueError,match='publication failure'):
            with m.paused_owner(process.pid,expected) as alive:
                assert alive
                assert Path(f'/proc/{process.pid}/stat').read_text().rsplit(')',1)[1].split()[0]=='T'
                raise ValueError('publication failure')
        import time
        for _ in range(50):
            if Path(f'/proc/{process.pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='T':break
            time.sleep(.02)
        else:raise AssertionError('Owner left paused')
        assert process.poll() is None
    finally:
        process.terminate();process.wait(timeout=5)


def test_unrelated_process_is_never_paused():
    import subprocess
    import pytest
    m=module();process=subprocess.Popen([sys.executable,'-c','import time;time.sleep(30)'])
    try:
        with pytest.raises(RuntimeError,match='command differs'):
            with m.paused_owner(process.pid,m.identity(process.pid)):pass
        assert Path(f'/proc/{process.pid}/stat').read_text().rsplit(')',1)[1].split()[0]!='T'
    finally:
        process.terminate();process.wait(timeout=5)
