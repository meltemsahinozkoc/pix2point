"""Pure split checks: no training dependencies or data arrays."""
import json
from pathlib import Path
import pytest
from ditr_dgcnn.splits import load_split,labeled_subset,room_hash
ROOT=Path(__file__).resolve().parents[1]
ROOM='Area_1/office_10'

def test_primary_manifests_and_subset_independence():
    a=load_split(ROOT/'configs/final/area5_labels25.json');b=load_split(ROOT/'configs/final/area5_labels100.json')
    assert len(a['train_pool'])==204 and len(a['val'])==68 and len(a['labeled_train'])==51
    assert a['val']==a['test']==a['benchmark_eval']
    assert a['distill_train']==b['distill_train']==b['train_pool']==b['labeled_train']
    assert ROOM in a['train_pool'] and ROOM in a['distill_train']
    assert a['labeled_train']==labeled_subset(a['train_pool'],.25,1729)
    assert not set(a['train_pool']) & set(a['val'])


@pytest.mark.parametrize('mutation', ['partial','other_area','train_leak','pretrain_leak','duplicate','malformed','missing_benchmark','label_subset','inventory_hash'])
def test_reference_rejects_unsafe_splits(tmp_path,mutation):
    data=json.loads((ROOT/'configs/final/area5_labels25.json').read_text())
    if mutation=='partial':data['test']=data['test'][:-1]
    elif mutation=='other_area':data['val']=data['test']=['Area_3/fake_1']
    elif mutation=='train_leak':data['train_pool'].append(data['val'][0])
    elif mutation=='pretrain_leak':data['distill_train'].append(data['val'][0])
    elif mutation=='duplicate':data['train_pool'].append(data['train_pool'][0])
    elif mutation=='malformed':data['val'][0]='Area 10/office'
    elif mutation=='missing_benchmark':data['benchmark_eval'].pop()
    elif mutation=='label_subset':data['labeled_train'].pop()
    elif mutation=='inventory_hash':data['provenance']['inventory_sha256']='0'*64
    path=tmp_path/'split.json';path.write_text(json.dumps(data))
    with pytest.raises(ValueError):load_split(path)


def test_legacy_overlap_still_rejected(tmp_path):
    path=tmp_path/'split.json';path.write_text(json.dumps(dict(train=['Area_1/room_1'],val=['Area_5/room_1'],test=['Area_5/room_1'])))
    with pytest.raises(ValueError,match='overlap'):load_split(path)



def test_cannot_shrink_canonical_inventory_even_with_new_internal_hash(tmp_path):
    data=json.loads((ROOT/'configs/final/area5_labels25.json').read_text())
    room=data['test'][-1]
    for key in ('test','val','benchmark_eval','inventory'):
        data[key].remove(room)
    data['provenance']['inventory_sha256']=room_hash(data['inventory'])
    path=tmp_path/'split.json';path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='canonical inventory'):
        load_split(path)


def test_primary_pilot_and_historical_profiles():
    for budget in (25,100):
        primary=load_split(ROOT/f'configs/final/area5_labels{budget}.json')
        pilot=load_split(ROOT/f'configs/final/area5_area3pilot_labels{budget}.json')
        assert primary['train_pool']==pilot['train_pool']
        assert primary['labeled_train']==pilot['labeled_train']
        assert primary['benchmark_eval']==pilot['benchmark_eval']
        assert len(pilot['distill_train'])==23
        assert ROOM not in pilot['distill_train']
    historical=load_split(ROOT/'configs/final/historical_162_42_68.json')
    assert [len(historical[k]) for k in ('train_pool','val','test')]==[162,42,68]
    smoke=load_split(ROOT/'configs/cached_dgcnn/area3_18train_5val.json')
    assert len(smoke['train_pool'])==18 and len(smoke['val'])==5
