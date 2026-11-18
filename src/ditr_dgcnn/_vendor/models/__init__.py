"""Load exact Meltem sources while resolving their legacy bare dgcnn import."""
import builtins
import importlib.util
from pathlib import Path
import sys
from . import dgcnn


def _load_distill():
    fullname = __name__ + ".distill"
    if fullname in sys.modules:
        return sys.modules[fullname]
    spec = importlib.util.spec_from_file_location(fullname, Path(__file__).with_name("distill.py"))
    module = importlib.util.module_from_spec(spec)
    original_import = builtins.__import__

    def source_import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "dgcnn" and level == 0:
            return dgcnn
        return original_import(name, globals, locals, fromlist, level)

    # Only this module's import namespace changes; upstream bytes and global
    # sys.modules['dgcnn'] remain untouched.
    module.__dict__["__builtins__"] = dict(vars(builtins), __import__=source_import)
    sys.modules[fullname] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(fullname, None)
        raise
    return module


distill = _load_distill()
DGCNNDistill = distill.DGCNNDistill
DGCNNSeg = dgcnn.DGCNNSeg
save_encoder = distill.save_encoder
load_encoder = distill.load_encoder
