"""Check boundary/duplicate points, narrow rooms and voxel representatives."""
import numpy as np
import pytest
from ditr_dgcnn._vendor.data.s3dis import Room,make_sample as original
from ditr_dgcnn.sampling import make_sample,voxel_indices
from ditr_dgcnn._vendor.data.s3dis import voxel_indices as original_voxels


@pytest.mark.parametrize('scale',[.1,1.5,12.])
@pytest.mark.parametrize('voxel',[0,.02])
def test_identical_samples(scale,voxel):
    rng=np.random.default_rng(18)
    xyz=rng.random((3000,3))*scale-3
    xyz[:50]=xyz[50:100]
    xyz[100:120,:2]=np.array([[-3,-3],[-1.5,-1.5]])[np.arange(20)%2]
    room=Room('Area_1','office_1',xyz,rng.integers(0,256,(len(xyz),3),dtype=np.uint8),
              rng.integers(0,13,len(xyz)),np.arange(len(xyz),dtype=np.int32))
    for seed in (0,1,2,3,4,5,2**32-1):
        a=original(room,n=4096,block=1.5,voxel=voxel,seed=seed)
        b=make_sample(room,n=4096,block=1.5,voxel=voxel,seed=seed)
        np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_array_equal(a[1],b[1])
        for key in a[2]:np.testing.assert_array_equal(a[2][key],b[2][key])


def test_voxel_packing_preserves_first_row():
    rng=np.random.default_rng(0)
    for voxel in (.001,.02,.7):
        xyz=rng.normal(size=(10000,3));xyz[:100]=xyz[100:200]
        np.testing.assert_array_equal(voxel_indices(xyz,voxel),original_voxels(xyz,voxel))
