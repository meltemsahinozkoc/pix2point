"""DGCNN adapters for the pinned official DINO in the Room runtime."""

def register():
    """Register extension classes after the official checkout is on sys.path."""
    from . import data, model, trainer, checkpoint, deferred_validation

__all__ = ["register"]
