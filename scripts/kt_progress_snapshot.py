"""Read completed artifacts and estimate remaining preparation work on a CPU host."""
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import time

ROOT=Path('/home/work/minki/pix2point_data/full-main61549c9')
LOG=Path('/home/work/minki/pix2point_full_s3dis/logs')
now=time.time()
views=json.loads((LOG/'geometry-inventory.json').read_text())['room_views']
points={room:json.loads((ROOT/'room_arrays'/room/'metadata.json').read_text())['num_points'] for room in views}
weight={room:points[room]*count for room,count in views.items() if count>0}
total=sum(weight.values())
out=dict(time_utc=datetime.now(timezone.utc).isoformat(),source_rooms=len(points),target_rooms=len(weight),total_views=sum(views.values()))
for stage in ('geometry','baseline','random','consistency','bilinear','patch_reliability','joint'):
    complete=[];partial=[];rates=[];dates=[];seconds=[];done_views=0
    for room in weight:
        base=ROOT/'teacher/baseline'/room
        folder=base if stage in ('geometry','baseline') else ROOT/'teacher'/stage/room
        marker=folder/('geometry.json' if stage=='geometry' else 'verification.json')
        if marker.exists():
            data=json.loads((folder/('geometry.json' if stage=='geometry' else 'metadata.json')).read_text())
            complete.append(room);done_views+=views[room]
            elapsed=data.get('seconds',0)
            if elapsed>0:rates.append(weight[room]/elapsed);seconds.append(elapsed)
            dates.append((marker.stat().st_mtime,weight[room],views[room],elapsed))
        elif stage in ('geometry','baseline'):
            start=folder/('GEOMETRY_STARTED.json' if stage=='geometry' else 'FEATURES_STARTED.json')
            if start.exists():
                pattern='geometry/*.npz' if stage=='geometry' else 'feature_maps/*.npy'
                n=sum(1 for _ in folder.glob(pattern))
                partial.append(dict(room=room,views=n,total=views[room],age_seconds=now-json.loads(start.read_text())['started_unix']))
    complete_weight=sum(weight[r] for r in complete)
    partial_weight=sum(weight[r['room']]*min(1,r['views']/r['total']) for r in partial)
    recent=[r for r in dates if r[0]>=now-1800]
    out[stage]=dict(rooms_complete=len(complete),views_complete=done_views,weighted_progress=(complete_weight+partial_weight)/total,
        active=partial,completed_work=complete_weight,remaining_work=total-complete_weight-partial_weight,
        summed_room_seconds=sum(seconds),median_work_rate=statistics.median(rates) if rates else None,
        recent30min_rooms=len(recent),recent30min_work=sum(r[1] for r in recent),
        earliest_completion_utc=datetime.fromtimestamp(min(r[0] for r in dates),timezone.utc).isoformat() if dates else None,
        latest_completion_utc=datetime.fromtimestamp(max(r[0] for r in dates),timezone.utc).isoformat() if dates else None)
print(json.dumps(out,indent=2))
