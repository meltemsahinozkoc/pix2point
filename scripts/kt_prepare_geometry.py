"""Project full S3DIS on KT_CPU; feature extraction consumes completed rooms."""
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import traceback

from aligned_data.config import validate_config, write_json
from aligned_data.full import inventory_raw, inventory_registered
from aligned_data.pipeline import build_geometry
from aligned_data.registered import AREA_MAPPING

DB = Path('/home/work/minki/pix2point_data')
ROOT = DB / 'full-main61549c9'
RAW = DB / 'S3DIS/Stanford3dDataset_v1.2'
REGISTERED = DB / 'Stanford2D3DS'
LOG = Path('/home/work/minki/pix2point_full_s3dis/logs')


def room_config(room):
    area = room.split('/')[0]
    registered = REGISTERED if area == 'Area_5' else REGISTERED / AREA_MAPPING[area][0]
    return validate_config(dict(room_id=room, room_cache=str(ROOT/'room_arrays'/room),
        registered_root=str(registered), output_root=str(ROOT/'teacher/baseline'/room),
        torch_hub=str(DB/'torch_hub'), device='cuda:0'))


def one_room(room):
    metadata = build_geometry(room_config(room))
    return dict(room_id=room, num_views=len(metadata['views']), seconds=metadata['seconds'])


def main():
    try:
        inventory = inventory_raw(RAW)
        registered = inventory_registered(REGISTERED)
        rooms = [room for room in inventory['rooms'] if registered['rooms'][room] > 0]
        write_json(LOG/'geometry-inventory.json', dict(num_rooms=len(rooms),
            room_views=registered['rooms'], no_views=[r for r in inventory['rooms'] if r not in rooms]))
        with ProcessPoolExecutor(max_workers=6) as pool:
            futures = {pool.submit(one_room, room): room for room in rooms}
            for i, future in enumerate(as_completed(futures), 1):
                row = future.result()
                print(json.dumps(dict(stage='geometry-room-complete', completed=i, total=len(rooms), **row)), flush=True)
        write_json(LOG/'geometry-complete.json', dict(status='COMPLETE', num_rooms=len(rooms)))
    except BaseException as error:
        write_json(LOG/'geometry-error.json', dict(error=repr(error), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
