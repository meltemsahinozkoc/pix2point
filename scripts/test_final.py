"""Bounded CPU regression runner using unchanged pinned DITR modules."""
import os
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
def initialize():
    from ditr_dgcnn.runtime import bootstrap
    from ditr_dgcnn.upstream import minimal_runtime
    minimal_runtime(bootstrap(os.environ.get('DITR_ROOT')))
    import torch
    torch.set_num_threads(1)
    from ditr_dgcnn import register
    register()
initialize()

def main():
    import torch
    torch.multiprocessing.set_start_method('spawn', force=True)
    import pytest
    class SyntheticOnly:
        def pytest_collection_modifyitems(self, items):
            real_tests = {'test_real_room_office_1', 'test_real_s3dis_samples_through_model'}
            for item in items:
                if item.name in real_tests:
                    item.add_marker(pytest.mark.skip(reason='Real-data execution excluded by the synthetic runner'))
    return pytest.main(sys.argv[1:] or ['-q','tests'], plugins=[SyntheticOnly()])

if __name__ == '__main__':
    raise SystemExit(main())
