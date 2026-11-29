"""Compare full-data aggregation against the previously reviewed torch kernel."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from patch_alignment.targets import METHODS, aggregate, policy_for
from patch_alignment.fast_targets import aggregate as fast_aggregate


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('implementation',[aggregate,fast_aggregate])
def test_existing_policy_matches_reviewed_torch_kernel(tmp_path, monkeypatch, method,implementation):
    path=Path(__file__).parent/'fixtures/legacy_p2_reference.py'
    spec=importlib.util.spec_from_file_location('legacy_p2_reference',path)
    ref=importlib.util.module_from_spec(spec);spec.loader.exec_module(ref)
    rng=np.random.default_rng(14)
    n,views,grid=9,7,2
    maps=rng.normal(size=(views,384,grid,grid)).astype(np.float32)
    records=[];cameras=[]
    for view in range(views):
        uv=rng.uniform(.05,3.95,size=(n,2)).astype(np.float32)
        visible=rng.uniform(size=n)>.2
        residual=rng.uniform(0,.2,size=n).astype(np.float32)
        chosen=np.flatnonzero(visible).astype(np.int32)
        np.save(tmp_path/f'{view}.npy',maps[view])
        records.append(dict(row=dict(feature_map=f'{view}.npy',original_wh=[4,4],view_id=view),
            point=chosen,uv=uv[chosen],residual=residual[chosen],tolerance=.2))
        cameras.append((uv,dict(consistent=visible,residual=residual,
            front=visible,inside=visible,has_depth=visible),np.zeros((4,4))))
    monkeypatch.setattr(ref,'project',lambda xyz,uv,pose,convention:(uv,pose))
    monkeypatch.setattr(ref,'visibility',lambda uv,pose,depth,tolerance:pose)
    policy=policy_for(method)
    old=ref.build_room_targets_p2(np.zeros((n,3)),cameras,maps,
        ref.Preprocess(image_size=28), 'w2c_opencv',.2,'cpu',False,policy)
    result,counts,valid=implementation(tmp_path,records,n,policy)
    np.testing.assert_array_equal(valid,old['valid'])
    np.testing.assert_array_equal(counts,old['n_views'])
    np.testing.assert_allclose(result.astype(np.float16),old['target'],atol=1e-4,rtol=1e-3)
    subset=np.array([0,3,8])
    sampled,scounts,svalid=implementation(tmp_path,records,n,policy,only_ids=subset)
    np.testing.assert_allclose(sampled,result[subset],atol=1e-6)
    np.testing.assert_array_equal(scounts,counts[subset])
    np.testing.assert_array_equal(svalid,valid[subset])
