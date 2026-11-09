"""Sequential generation for the complete official Area 3 release."""
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import re

from .config import sha256, validate_config, validation_session, write_json
from .pipeline import build
from .rooms import _object_files, prepare_room
from .verify import verify_cache

AREA3_ROOMS = tuple(
    f"Area_3/{kind}_{i}"
    for kind, count in (("WC", 2), ("conferenceRoom", 1), ("hallway", 6),
                        ("lounge", 2), ("office", 10), ("storage", 2))
    for i in range(1, count + 1))
NO_REGISTERED_VIEWS = frozenset(("Area_3/hallway_5", "Area_3/storage_2"))
AREA3_VIEW_COUNT = 3704
_VIEW = re.compile(r"^camera_[A-Za-z0-9]+_(?P<room>[A-Za-z]+_\d+)_frame_\d+$")


def area3_layout(db_root):
    """Return the documented paths below an explicit storage directory."""
    value = os.fspath(db_root)
    if not isinstance(value, str) or not value.strip():
        raise ValueError("db_root must be a nonempty path")
    value = os.path.expandvars(os.path.expanduser(value))
    if re.search(r"\$\{?\w+", value):
        raise ValueError(f"Unresolved environment variable in db_root: {value}")
    root = Path(value).resolve()
    if root.exists() and not root.is_dir():
        raise ValueError(f"db_root is not a directory: {root}")
    teacher = root / "pix2point/teacher/Area_3"
    return dict(db_root=root, s3dis_root=root / "S3DIS/Stanford3dDataset_v1.2",
                registered_root=root / "Stanford2D3DS/area_3",
                room_arrays=root / "pix2point/room_arrays/Area_3",
                teacher_root=teacher, index=teacher / "index.json",
                torch_hub=root / "torch_hub")


def inventory_area3(s3dis_root, registered_root):
    """Read-only completeness check of all 23 rooms and 3,704 paired views."""
    raw = Path(s3dis_root).expanduser().resolve()
    registered = Path(registered_root).expanduser().resolve()
    area = raw / "Area_3"
    if not area.is_dir():
        raise FileNotFoundError(f"Area 3 annotation root missing: {area}")
    found = {f"Area_3/{path.name}" for path in area.iterdir() if path.is_dir()}
    expected = set(AREA3_ROOMS)
    if found != expected:
        raise ValueError(f"Incomplete Area 3 room inventory at {area}: "
                         f"missing={sorted(expected - found)}, unexpected={sorted(found - expected)}")
    for room in AREA3_ROOMS:
        for path in _object_files(raw / room / "Annotations"):
            if path.stat().st_size == 0:
                raise ValueError(f"Empty annotation file: {path}")
    modalities = {}
    for domain, extension in (("rgb", "png"), ("depth", "png"), ("pose", "json")):
        directory = registered / "data" / domain
        if not directory.is_dir():
            raise FileNotFoundError(f"Registered {domain} directory missing: {directory}")
        files = sorted(path for path in directory.glob(f"*.{extension}") if path.is_file())
        if not files:
            raise ValueError(f"Registered {domain} directory is empty: {directory}")
        suffix = f"_domain_{domain}.{extension}"
        stems = set()
        for path in files:
            stem = path.name.removesuffix(suffix)
            match = _VIEW.fullmatch(stem) if path.name.endswith(suffix) else None
            if match is None or f"Area_3/{match['room']}" not in expected:
                raise ValueError(f"Unexpected registered view identity: {path}")
            if path.stat().st_size == 0:
                raise ValueError(f"Empty registered {domain} file: {path}")
            stems.add(stem)
        modalities[domain] = stems
    for domain in ("depth", "pose"):
        missing = modalities["rgb"] - modalities[domain]
        extra = modalities[domain] - modalities["rgb"]
        if missing or extra:
            raise ValueError(f"Unpaired registered {domain} at {registered / 'data' / domain}: "
                             f"missing={sorted(missing)[:3]}, extra={sorted(extra)[:3]}")
    if len(modalities["rgb"]) != AREA3_VIEW_COUNT:
        raise ValueError(f"Incomplete Area 3 registered inventory at {registered}: "
                         f"expected {AREA3_VIEW_COUNT} views, found {len(modalities['rgb'])}")
    counts = dict.fromkeys(AREA3_ROOMS, 0)
    for stem in modalities["rgb"]:
        counts[f"Area_3/{_VIEW.fullmatch(stem)['room']}"] += 1
    no_views = {room for room, count in counts.items() if count == 0}
    if no_views != NO_REGISTERED_VIEWS:
        raise ValueError(f"Unexpected rooms without registered views: {sorted(no_views)}; "
                         f"expected {sorted(NO_REGISTERED_VIEWS)}")
    return dict(s3dis_root=str(raw), registered_root=str(registered),
                num_rooms=len(counts), num_views=sum(counts.values()),
                rooms=[dict(room_id=room, num_views=count) for room, count in counts.items()])


@contextmanager
def _output_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ".generate.lock"
    # Keep the inode after release: unlinking a lock file allows competing locks.
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise FileExistsError(f"Area 3 generation is already running: {path}") from error
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def _existing_index(layout, inventory):
    path = layout["index"]
    if not path.exists():
        return None
    previous = json.loads(path.read_text())
    if (not isinstance(previous, dict) or previous.get("schema_version") != 1
            or previous.get("complete") is not True or previous.get("area") != "Area_3"
            or previous.get("inputs") != {key: inventory[key] for key in ("s3dis_root", "registered_root")}):
        raise ValueError(f"Incompatible existing Area 3 index: {path}")
    rows = previous.get("rooms", [])
    if (not isinstance(rows, list) or len(rows) != len(AREA3_ROOMS)
            or {row.get("room_id") for row in rows} != set(AREA3_ROOMS)):
        raise ValueError(f"Incomplete existing Area 3 index: {path}")
    for row in rows:
        room = row["room_id"].split("/")[1]
        source = (layout["room_arrays"] / room).resolve()
        if row.get("room_cache") != str(source) or sha256(source / "metadata.json") != row.get("source_metadata_sha256"):
            raise ValueError(f"Existing index source identity differs: {source}")
        if row["room_id"] in NO_REGISTERED_VIEWS:
            if row.get("status") != "NO_REGISTERED_VIEWS" or row.get("num_views") != 0:
                raise ValueError(f"Existing no-view index entry differs: {row['room_id']}")
        else:
            target = (layout["teacher_root"] / room).resolve()
            if row.get("status") != "VERIFIED" or row.get("root") != str(target):
                raise ValueError(f"Existing index target identity differs: {target}")
            for filename, field in (("metadata.json", "metadata_sha256"),
                                    ("verification.json", "verification_sha256")):
                if sha256(target / filename) != row.get(field):
                    raise ValueError(f"Existing index digest differs: {target / filename}")
    return previous


def _verified_report(target, source):
    path = target / "verification.json"
    previous = json.loads(path.read_text()) if path.exists() else None
    if previous is not None and (not isinstance(previous, dict)
            or previous.get("status") != "PASS"
            or previous.get("metadata_sha256") != sha256(target / "metadata.json")):
        raise ValueError(f"Existing verification does not match cache metadata: {path}")
    result = verify_cache(target, source, write_report=False)
    if result.get("status") != "PASS" or result.get("counts_match") is not True:
        raise ValueError(f"Cache verification failed: {target}")
    if previous is not None:
        for key in ("status", "room_id", "num_points", "num_views", "valid_points",
                    "coverage", "counts_match", "metadata_sha256"):
            if previous.get(key) != result.get(key):
                raise ValueError(f"Existing verification differs in {key}: {path}")
    else:
        write_json(path, result)
    return result


@validation_session()
def generate_area3(db_root, *, device="cuda:0"):
    """Build and verify all Area 3 caches; publish the index only on success."""
    layout = area3_layout(db_root)
    inventory = inventory_area3(layout["s3dis_root"], layout["registered_root"])
    with _output_lock(layout["teacher_root"]):
        previous = _existing_index(layout, inventory)
        rows = []
        for ordinal, item in enumerate(inventory["rooms"], 1):
            room_id = item["room_id"]
            room = room_id.split("/")[1]
            source = (layout["room_arrays"] / room).resolve()
            target = (layout["teacher_root"] / room).resolve()
            print(json.dumps(dict(stage="room", room_id=room_id, room=ordinal,
                                  total=len(AREA3_ROOMS), num_views=item["num_views"])), flush=True)
            try:
                prepare_room(layout["s3dis_root"], room_id, source)
                source_meta = json.loads((source / "metadata.json").read_text())
                row = dict(room_id=room_id, room_cache=str(source),
                           source_metadata_sha256=sha256(source / "metadata.json"),
                           num_points=source_meta["num_points"], num_views=item["num_views"])
                if item["num_views"] == 0:
                    if target.exists():
                        raise FileExistsError(f"Unexpected teacher output for a no-view room: {target}")
                    row.update(status="NO_REGISTERED_VIEWS", valid_points=0, coverage=0.0)
                else:
                    config = validate_config(dict(room_id=room_id, room_cache=str(source),
                        registered_root=str(layout["registered_root"]), output_root=str(target),
                        torch_hub=str(layout["torch_hub"]), device=device))
                    metadata = build(config)
                    result = _verified_report(target, source)
                    if (metadata.get("room_id") != room_id or result.get("room_id") != room_id
                            or result["num_views"] != item["num_views"]
                            or result["num_points"] != row["num_points"]):
                        raise ValueError(f"Cache counts or identity differ from Area 3 inputs: {target}")
                    row.update(status="VERIFIED", root=str(target), valid_points=result["valid_points"],
                               coverage=result["coverage"], metadata_sha256=result["metadata_sha256"],
                               verification_sha256=sha256(target / "verification.json"))
                rows.append(row)
            except (OSError, ValueError, RuntimeError) as error:
                raise ValueError(f"Area 3 generation failed for {room_id}: {error}") from error
        summary = dict(num_rooms=len(rows), verified_rooms=sum(row["status"] == "VERIFIED" for row in rows),
                       no_registered_views=sum(row["status"] == "NO_REGISTERED_VIEWS" for row in rows),
                       num_views=sum(row["num_views"] for row in rows),
                       num_points=sum(row["num_points"] for row in rows),
                       valid_points=sum(row["valid_points"] for row in rows))
        if (summary["num_rooms"], summary["verified_rooms"], summary["no_registered_views"],
                summary["num_views"]) != (23, 21, 2, AREA3_VIEW_COUNT):
            raise ValueError("Area 3 completion counts do not match the official inventory")
        result = dict(schema_version=1, complete=True, area="Area_3",
                      inputs={key: inventory[key] for key in ("s3dis_root", "registered_root")},
                      rooms=rows, summary=summary)
        if previous is not None:
            if result != previous:
                raise ValueError(f"Existing complete index differs; preserved {layout['index']}")
        else:
            write_json(layout["index"], result)
        return result
