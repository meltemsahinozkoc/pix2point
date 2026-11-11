"""Exact release-specific derived inputs; original annotation bytes stay intact.

Catalog verified by the 2026-10-30 fulltrain derived_input_repairs.json. These
are identity guards, not general input cleaning: all other corruption fails.
"""
import hashlib
from pathlib import Path

BYTE_REPAIR = {
    "path": "Area_5/office_19/Annotations/ceiling_1.txt",
    "original_sha256": "33e910cec0771ffbebdfbe414c05fcc31e9b73371e918be9e6ef4ab2c34547f0",
    "derived_sha256": "b81d617104f254c53af4c82645abee60d5146f63c54ca991d4c1380dbf1dd0d2",
    "byte_offset": 19545475, "line": 323474, "token": 6, "rows": 348570,
    "before": b"103.0\x100000", "after": b"103.00000",
}
DUPLICATE_REPAIR = {
    "path": "Area_5/office_36/Annotations/wall_3 (1).txt",
    "canonical_path": "Area_5/office_36/Annotations/wall_3.txt",
    "original_sha256": "054cdc5195780c58e1f43c6daf7db5380b8f01121318929970917a79fff4bb6a",
    "derived_sha256": "054cdc5195780c58e1f43c6daf7db5380b8f01121318929970917a79fff4bb6a",
    "rows": 69245,
}


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def repair_bytes(data, spec):
    """Return the one-byte derived input after every catalog guard succeeds."""
    if _digest(data) != spec["original_sha256"]:
        raise ValueError("Known annotation repair original SHA256 differs")
    lines = data.splitlines()
    offset = spec["byte_offset"]
    if (len(lines) != spec["rows"] or data.count(b"\x10") != 1
            or data[offset:offset + 1] != b"\x10"
            or data[:offset].count(b"\n") + 1 != spec["line"]):
        raise ValueError("Known annotation repair row/line/byte guard differs")
    tokens = lines[spec["line"] - 1].split()
    if len(tokens) != 6 or tokens[spec["token"] - 1] != spec["before"]:
        raise ValueError("Known annotation repair token guard differs")
    derived = data[:offset] + data[offset + 1:]
    derived_lines = derived.splitlines()
    if (len(derived_lines) != spec["rows"]
            or derived_lines[spec["line"] - 1].split()[spec["token"] - 1] != spec["after"]
            or _digest(derived) != spec["derived_sha256"]):
        raise ValueError("Known annotation repair derived SHA256 or row guard differs")
    return derived


def derived_annotation(root, path):
    """Return optional in-memory derived bytes and the exact repair record."""
    relative = Path(path).relative_to(root).as_posix()
    if relative != BYTE_REPAIR["path"]:
        return None, None
    data = Path(path).read_bytes()
    # A clean release copy is already canonical and requires no transformation.
    if b"\x10" not in data:
        return None, None
    derived = repair_bytes(data, BYTE_REPAIR)
    record = {key: value for key, value in BYTE_REPAIR.items() if key not in ("before", "after")}
    record.update(action="delete_one_embedded_0x10", before_hex=BYTE_REPAIR["before"].hex(),
                  after_hex=BYTE_REPAIR["after"].hex())
    return derived, record


def known_duplicate(root, path):
    """Exclude only the verified byte-identical extra file, retaining canonical rows."""
    relative = Path(path).relative_to(root).as_posix()
    if relative != DUPLICATE_REPAIR["path"]:
        raise ValueError(f"Unexpected annotation file: {path}")
    data = Path(path).read_bytes()
    canonical = Path(root) / DUPLICATE_REPAIR["canonical_path"]
    other = canonical.read_bytes()
    if (data != other or _digest(data) != DUPLICATE_REPAIR["original_sha256"]
            or _digest(other) != DUPLICATE_REPAIR["derived_sha256"]
            or len(data.splitlines()) != DUPLICATE_REPAIR["rows"]):
        raise ValueError(f"Known annotation duplicate hash/row guard differs: {path}")
    return dict(DUPLICATE_REPAIR, action="exclude_identical_duplicate_keep_canonical_once")
