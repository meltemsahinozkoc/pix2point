"""Load real pinned runtime modules without importing every optional backbone.

Only package initializers are bypassed; builders, losses, collation, trainer,
checkpoint hooks and tester execute the unchanged upstream source.
"""
import importlib
import importlib.util
import sys
import types
from pathlib import Path


def minimal_runtime(root=None):
    if root is None:
        spec = importlib.util.find_spec("pointcept")
        if spec is None:
            raise ImportError("Supply the pinned DITR checkout on PYTHONPATH")
        root = Path(spec.origin).parent.parent
    root = Path(root)
    for name in ("models", "datasets", "engines.hooks"):
        fullname = "pointcept." + name
        if fullname not in sys.modules:
            package = types.ModuleType(fullname)
            package.__path__ = [str(root / "pointcept" / name.replace(".", "/"))]
            package.__package__ = fullname
            sys.modules[fullname] = package
    models = sys.modules["pointcept.models"]
    models.build_model = importlib.import_module("pointcept.models.builder").build_model
    datasets = sys.modules["pointcept.datasets"]
    datasets.build_dataset = importlib.import_module("pointcept.datasets.builder").build_dataset
    utils = importlib.import_module("pointcept.datasets.utils")
    datasets.collate_fn, datasets.point_collate_fn = utils.collate_fn, utils.point_collate_fn
    hooks = sys.modules["pointcept.engines.hooks"]
    hooks.HookBase = importlib.import_module("pointcept.engines.hooks.default").HookBase
    hooks.build_hooks = importlib.import_module("pointcept.engines.hooks.builder").build_hooks
    importlib.import_module("pointcept.engines.hooks.misc")
