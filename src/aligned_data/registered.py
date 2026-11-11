"""Observed same-room RGB/depth/pose inventories for the seven registered areas.

Paired file sets detect missing modalities. They cannot prove that a complete
triplet is absent from an extraction without an authoritative view manifest.
"""
from pathlib import Path
import re

AREA_MAPPING = {
    "Area_1": ("area_1",), "Area_2": ("area_2",), "Area_3": ("area_3",),
    "Area_4": ("area_4",), "Area_5": ("area_5a", "area_5b"), "Area_6": ("area_6",),
}
_VIEW = re.compile(r"^camera_[A-Za-z0-9]+_(?P<room>[A-Za-z]+_\d+)_frame_\d+$")


def area_roots(registered_root, area):
    root = Path(registered_root).expanduser().resolve()
    names = AREA_MAPPING[area]
    if root.name.startswith("area_"):
        if root.name not in names:
            raise ValueError("registered_root area differs from room_id")
        return (root,)
    if (root / "data").is_dir() and area != "Area_5":
        return (root,)  # Legacy per-room configs may use a custom leaf name.
    return tuple(root / name for name in names)


def subtree_views(root, *, expected_rooms=None, room=None):
    """Validate all observed files in one subtree, returning sorted RGB paths."""
    root = Path(root)
    modalities = {}
    images = {}
    for domain, extension in (("rgb", "png"), ("depth", "png"), ("pose", "json")):
        directory = root / "data" / domain
        if not directory.is_dir():
            raise FileNotFoundError(f"Registered {domain} directory missing: {directory}")
        suffix = f"_domain_{domain}.{extension}"
        stems = set()
        paths = directory.iterdir() if room is None else directory.glob(f"*_{room}_frame_*{suffix}")
        for path in sorted(paths):
            if path.name in {".gitkeep", ".DS_Store"} or path.name.endswith("Zone.Identifier"):
                continue
            stem = path.name.removesuffix(suffix)
            match = _VIEW.fullmatch(stem) if path.name.endswith(suffix) else None
            if not path.is_file() or match is None:
                raise ValueError(f"Unexpected registered view identity: {path}")
            if expected_rooms is not None and match["room"] not in expected_rooms:
                raise ValueError(f"Registered view names an unknown room: {path}")
            if path.stat().st_size == 0:
                raise ValueError(f"Empty registered {domain} file: {path}")
            stems.add(stem)
            if domain == "rgb":
                images[stem] = path
        if not stems and room is None:
            raise ValueError(f"Registered {domain} directory is empty: {directory}")
        modalities[domain] = stems
    for domain in ("depth", "pose"):
        missing = modalities["rgb"] - modalities[domain]
        extra = modalities[domain] - modalities["rgb"]
        if missing or extra:
            raise ValueError(f"Unpaired registered {domain} in {root}: "
                             f"missing={sorted(missing)[:3]}, extra={sorted(extra)[:3]}")
    return [images[stem] for stem in sorted(images)]


def room_images(registered_root, room_id):
    """Select exactly one camera room, preserving subtree identity for Area 5."""
    area, room = room_id.split("/")
    images = []
    for root in area_roots(registered_root, area):
        for image in subtree_views(root, room=room):
            stem = image.name.removesuffix("_domain_rgb.png")
            if _VIEW.fullmatch(stem)["room"] == room:
                images.append(image)
    return sorted(images)
