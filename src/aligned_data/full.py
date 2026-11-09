"""Complete S3DIS preparation and verified teacher indexing, without split selection."""
import json
from pathlib import Path

from ditr_dgcnn.splits import S3DIS_INVENTORY_SHA256, S3DIS_ROOMS, validate_room_inventory
from ditr_dgcnn.protocol import _source_inventory, normalize_cache_areas, validate_teacher_scope
from .config import (sha256, validate_config, validate_geometry_device, validate_teacher_batch_size,
                     validate_aggregation_device, validation_session, write_json)
from .registered import AREA_MAPPING, _VIEW, subtree_views
from .rooms import _validate_existing, annotation_source, prepare_room


def inventory_raw(raw_root, *, areas=None):
    """Check all room names and read annotation bytes only in requested Areas."""
    areas = normalize_cache_areas(areas)
    root = Path(raw_root).expanduser().resolve()
    found = []
    unexpected = [path.name for path in root.glob('Area_*') if path.is_dir() and path.name not in AREA_MAPPING]
    if unexpected:
        raise ValueError(f"Unexpected S3DIS areas: {sorted(unexpected)}")
    for area in AREA_MAPPING:
        directory = root / area
        if not directory.is_dir():
            raise FileNotFoundError(f"S3DIS area directory missing: {directory}")
        found.extend(f"{area}/{path.name}" for path in directory.iterdir() if path.is_dir())
    rooms = validate_room_inventory(found)
    sources = {}
    for room_id in rooms:
        source = None
        if int(room_id[5]) in areas:
            _, source, _ = annotation_source(root, room_id, allow_known_repairs=True)
        sources[room_id] = source
    return dict(raw_root=str(root), rooms=sources)


def inventory_registered(registered_root):
    """Require all seven subtrees and exact pairing of their observed modalities.

    No expected view count is guessed. A wholly absent triplet requires an
    authoritative release view manifest to detect; this records observed IDs.
    """
    root = Path(registered_root).expanduser().resolve()
    counts = dict.fromkeys(S3DIS_ROOMS, 0)
    subtrees = {}
    for area, names in AREA_MAPPING.items():
        expected = {room.split('/')[1] for room in S3DIS_ROOMS if room.startswith(area + '/')}
        for name in names:
            images = subtree_views(root / name, expected_rooms=expected)
            identities = [image.name.removesuffix('_domain_rgb.png') for image in images]
            for identity in identities:
                counts[f"{area}/{_VIEW.fullmatch(identity)['room']}"] += 1
            subtrees[name] = dict(num_views=len(images), observed_view_ids=identities)
    if any(count > 65535 for count in counts.values()):
        raise ValueError("Registered room view count exceeds uint16")
    return dict(registered_root=str(root), rooms=counts, subtrees=subtrees,
                inventory_scope="observed_paired_triplets; wholly_missing_triplets_not_provable")


def _separate_output(output, *inputs):
    for source in inputs:
        if output == source or output in source.parents or source in output.parents:
            raise ValueError(f"Output and input roots must be separate: {output}, {source}")


def _source_base(root):
    nested = root / 'rooms'
    if nested.exists() and not nested.is_dir():
        raise ValueError(f"Nested source room layout is not a directory: {nested}")
    return nested if nested.is_dir() else root


def prepare_all(raw_root, room_cache_root):
    """Prepare exactly 272 rooms; existing source caches are verified and preserved."""
    raw = Path(raw_root).expanduser().resolve()
    output = Path(room_cache_root).expanduser().resolve()
    _separate_output(output, raw)
    inventory = inventory_raw(raw)
    source_base = _source_base(output)
    from .batch import _output_lock
    rows = []
    with _output_lock(output):
        for room_id in inventory['rooms']:
            target = prepare_room(raw, room_id, source_base / room_id, allow_known_repairs=True)
            metadata = json.loads((target / 'metadata.json').read_text())
            rows.append(dict(room_id=room_id, room_cache=str(target),
                             num_points=metadata['num_points'],
                             source_metadata_sha256=sha256(target / 'metadata.json'),
                             derived_input_repairs=inventory['rooms'][room_id].get('derived_input_repairs', [])))
    return dict(status='COMPLETE', num_rooms=len(rows), room_cache_root=str(output), rooms=rows)


def _existing_index(path, inputs, observed, areas):
    if not path.exists():
        return None
    previous = json.loads(path.read_text())
    if (not isinstance(previous, dict) or previous.get('schema_version') != 1
            or previous.get('complete') is not True or previous.get('dataset') != 'S3DIS'
            or previous.get('inputs') != inputs or previous.get('registered_inventory') != observed):
        raise ValueError(f"Incompatible existing full index: {path}")
    if validate_teacher_scope(previous) != areas:
        raise ValueError(f"Existing index requests different Areas; choose a fresh output_root: {path}")
    return previous


@validation_session()
def cache_all(raw_root, registered_root, room_cache_root, output_root, torch_hub, *,
              device='cuda:0', geometry_device='cpu', teacher_batch_size=1,
              aggregation_device='cpu', areas=None):
    """Validate all inputs, reuse compatible caches, publish one complete index.

    All 272 source rooms must exist; requested Areas receive full array checks.
    Per-room dense-cache schema and non-Area5 stage signatures stay unchanged.
    """
    from .batch import _output_lock, _verified_report
    from .pipeline import build
    areas = normalize_cache_areas(areas)
    validate_geometry_device(geometry_device, check_available=True)
    validate_teacher_batch_size(teacher_batch_size)
    validate_aggregation_device(aggregation_device, check_available=True)
    raw, registered, sources, output, hub = [Path(value).expanduser().resolve()
        for value in (raw_root, registered_root, room_cache_root, output_root, torch_hub)]
    _separate_output(output, raw, registered, sources, hub)
    # torch.hub may create its directory and download files during teacher load.
    _separate_output(hub, raw, registered, sources)
    inventory = inventory_raw(raw, areas=areas)
    observed = inventory_registered(registered)
    source_rows = {}
    source_base = _source_base(sources)
    # This entire loop is read-only, before the output directory/lock is created.
    for room_id in inventory['rooms']:
        source = source_base / room_id
        if not source.is_dir():
            raise FileNotFoundError(f"Prepared source room missing; run prepare-all: {source}")
        if int(room_id[5]) in areas:
            _validate_existing(source, inventory['rooms'][room_id])
        metadata = json.loads((source / 'metadata.json').read_text())
        source_rows[room_id] = dict(room_id=room_id, room_cache=str(source),
            source_metadata_sha256=sha256(source / 'metadata.json'), num_points=metadata['num_points'],
            num_views=observed['rooms'][room_id])
        repairs = (inventory['rooms'][room_id] or metadata.get('source', {})).get('derived_input_repairs')
        if repairs:
            source_rows[room_id]['derived_input_repairs'] = repairs
        if int(room_id[5]) in areas and observed['rooms'][room_id] == 0 and (output / room_id).exists():
            raise FileExistsError(f"Unexpected teacher output for no-view room: {output / room_id}")
    if len(areas) < 6:
        # Unrequested rooms still need complete, valid source metadata and array files.
        _source_inventory(sources)
    input_paths = dict(raw_root=str(raw), registered_root=str(registered), room_cache_root=str(sources))
    observed_record = {key: value for key, value in observed.items() if key != 'rooms'}
    index = output / 'index.json'
    _existing_index(index, input_paths, observed_record, areas)
    rows = []
    with _output_lock(output):
        # Re-read under lock so a concurrent publisher cannot be overwritten.
        previous = _existing_index(index, input_paths, observed_record, areas)
        for room_id in inventory['rooms']:
            row = source_rows[room_id]
            source, target = source_base / room_id, output / room_id
            if int(room_id[5]) not in areas:
                row.update(status='NOT_REQUESTED', valid_points=0, coverage=0.0,
                           reason='Area is outside the requested cache Areas')
            elif row['num_views'] == 0:
                row.update(status='NO_REGISTERED_VIEWS', valid_points=0, coverage=0.0,
                           reason='No same-room RGB/depth/pose triplets in the validated observed inventory')
            else:
                area = room_id.split('/')[0]
                # Retain the leaf path in old non-Area5 config signatures.
                registered_for_room = registered if area == 'Area_5' else registered / AREA_MAPPING[area][0]
                config = validate_config(dict(room_id=room_id, room_cache=str(source),
                    registered_root=str(registered_for_room), output_root=str(target), torch_hub=str(hub), device=device))
                if geometry_device != 'cpu':
                    config['geometry_device'] = geometry_device
                if teacher_batch_size != 1:
                    config['teacher_batch_size'] = teacher_batch_size
                if aggregation_device != 'cpu':
                    config['aggregation_device'] = aggregation_device
                metadata = build(config)
                result = _verified_report(target, source)
                if (metadata.get('room_id') != room_id or result.get('room_id') != room_id
                        or result.get('num_views') != row['num_views']
                        or result.get('num_points') != row['num_points']):
                    raise ValueError(f"Cache identity/counts differ from complete inputs: {target}")
                if result.get('valid_points', 0) <= 0:
                    raise ValueError(f"Registered views produced zero valid teacher points: {target}")
                row.update(status='VERIFIED', root=str(target), valid_points=result['valid_points'],
                           coverage=result['coverage'], metadata_sha256=result['metadata_sha256'],
                           verification_sha256=sha256(target / 'verification.json'))
            rows.append(row)
        validate_room_inventory([row['room_id'] for row in rows])
        result = dict(schema_version=1, complete=True, dataset='S3DIS',
            canonical_inventory_sha256=S3DIS_INVENTORY_SHA256, inputs=input_paths,
            registered_inventory=observed_record, rooms=rows,
            summary=dict(num_rooms=len(rows), verified_rooms=sum(r['status'] == 'VERIFIED' for r in rows),
                         no_registered_views=sum(r['status'] == 'NO_REGISTERED_VIEWS' for r in rows),
                         num_views=sum(r['num_views'] for r in rows), num_points=sum(r['num_points'] for r in rows),
                         valid_points=sum(r['valid_points'] for r in rows)))
        if len(areas) < 6:
            result['requested_areas'] = areas
            result['summary']['not_requested_rooms'] = sum(r['status'] == 'NOT_REQUESTED' for r in rows)
        if previous is not None:
            if result != previous:
                raise ValueError(f"Existing complete index differs; preserved {index}")
        else:
            write_json(index, result)
    return result
