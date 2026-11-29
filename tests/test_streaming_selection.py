"""Stress missing points, RNG ordering, threshold fallback, and view ties."""
import copy
import numpy as np
import pytest
from patch_alignment import targets
from patch_alignment.streaming_selection import selected_masks


@pytest.mark.parametrize('mode',['random','consistency','bilinear'])
@pytest.mark.parametrize('seed',[0,1,2])
def test_selection_matches_original(tmp_path,mode,seed):
    rng=np.random.default_rng(seed);records=[];n=57
    for vid in (8,1,4,2,9,0,7,3,6,5):
        values=rng.normal(size=(384,3,3)).astype(np.float32)
        if seed==1:values[:]=0
        np.save(tmp_path/f'{vid}.npy',values)
        ids=np.flatnonzero(rng.random(n)>.35).astype(np.int32)
        records.append(dict(row=dict(view_id=vid,feature_map=f'{vid}.npy',original_wh=[6,6]),
            point=ids,uv=rng.uniform(0,6,(len(ids),2)).astype(np.float32)))
    p=targets.policy_for(mode)
    expected=targets.selected_masks(tmp_path,copy.deepcopy(records),n,p)
    actual=selected_masks(tmp_path,copy.deepcopy(records),n,p)
    for a,b in zip(actual,expected):np.testing.assert_array_equal(a,b)
