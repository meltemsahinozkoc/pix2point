"""GPU interpolation must agree with the existing torch policy kernel."""
import pytest
import torch

from patch_alignment.targets import METHODS
from patch_alignment.gpu_targets import aggregate
from test_patch_alignment_port import test_existing_policy_matches_reviewed_torch_kernel as reference_check


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA required')
@pytest.mark.parametrize('method',METHODS)
def test_gpu_policy_equivalence(tmp_path,monkeypatch,method):
    reference_check(tmp_path,monkeypatch,method,aggregate)
