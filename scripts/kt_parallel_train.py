"""Run independent unchanged experiment chains when measured resources permit."""
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time
from aligned_data.config import sha256,write_json
from patch_alignment.targets import METHODS,policy_for
from kt_prepare_geometry import ROOT,LOG

REPO=Path(__file__).resolve().parents[1]
WORK=Path('/home/work/minki/pix2point_full_work')
GIB=2**30
MAX_JOBS=6
# Production probe: 4.123 GiB reserved; >1 GiB margin includes CUDA context.
# All live FP32 jobs independently measured at 4.572 GiB by nvidia-smi.
RESERVE_GIB=5.25


def seal_ready_methods():
    base=ROOT/'teacher/baseline/index.json'
    if not base.exists():return
    original=json.loads(base.read_text())
    if original.get('complete') is not True:return
    for method in METHODS:
        dest=ROOT/'teacher'/method/'index.json'
        if dest.exists():continue
        index=copy.deepcopy(original);ready=True
        for row in index['rooms']:
            if row['status']!='VERIFIED':continue
            folder=ROOT/'teacher'/method/row['room_id'];proof=folder/'verification.json'
            if not proof.exists():ready=False;break
            meta=json.loads((folder/'metadata.json').read_text());verified=json.loads(proof.read_text())
            if (verified.get('status')!='PASS' or verified.get('metadata_sha256')!=sha256(folder/'metadata.json')
                    or meta.get('patch_alignment')!=policy_for(method)
                    or meta.get('base_metadata_sha256')!=row['metadata_sha256']):
                raise ValueError(f'Invalid method proof: {method}/{row["room_id"]}')
            row.update(root=str(folder),valid_points=meta['valid_points'],coverage=meta['coverage'],
                       metadata_sha256=sha256(folder/'metadata.json'),verification_sha256=sha256(proof))
        if ready:
            index['summary']['valid_points']=sum(r['valid_points'] for r in index['rooms'])
            write_json(dest,index);print(json.dumps(dict(stage='method-index-ready',method=method)),flush=True)
    if all((ROOT/'teacher'/m/'index.json').exists() for m in METHODS):
        write_json(LOG/'variants-complete.json',dict(status='COMPLETE',methods=list(METHODS),
            num_rooms=sum(r['status']=='VERIFIED' for r in original['rooms'])))


def resources(active):
    free=float(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())/1024
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True)
    used={int(p):float(m)/1024 for line in text.splitlines() if line.strip() for p,m in [line.split(',')]}
    groups={}
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():continue
        try:
            fields=(entry/'stat').read_text().rsplit(')',1)[1].split()
            groups[int(entry.name)]=int(fields[2])
        except (OSError,ValueError,IndexError):pass
    unallocated=0
    for job in active.values():
        allocated=sum(memory for pid,memory in used.items() if groups.get(pid)==job['process'].pid)
        unallocated+=max(0,RESERVE_GIB-allocated)
    stats={line.split()[0]:int(line.split()[1]) for line in Path('/sys/fs/cgroup/memory.stat').read_text().splitlines()}
    limit=int(Path('/sys/fs/cgroup/memory.max').read_text())
    # File page cache is reclaimable. Retain room for loaders and current cache workers.
    host_ok=stats.get('anon',0)+(len(active)+1)*5*GIB < limit-12*GIB
    return free-unallocated>=RESERVE_GIB+2 and host_ok,free


def main():
    lock=(LOG/'parallel-train.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    probe=LOG/'training-memory-probe.json'
    if not probe.exists():raise RuntimeError('Measure unchanged production models before parallel launch')
    peak=max(r['reserved'] for r in json.loads(probe.read_text()).values())/GIB
    if peak+1>RESERVE_GIB:raise RuntimeError('Measured model exceeds scheduler reservation')
    print(json.dumps(dict(stage='parallel-queue-waiting',max_jobs=MAX_JOBS,reserve_gib=RESERVE_GIB,
                         model_peak_reserved_gib=peak)),flush=True)
    while not ((LOG/'cache-complete.json').exists() and (WORK/'envs/train/INSTALL_COMPLETE').exists()):time.sleep(15)
    subprocess.run([str(WORK/'envs/prep/bin/python'),'scripts/kt_make_variant_configs.py'],cwd=REPO,check=True)
    state_path=LOG/'parallel-train-state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {}
    if any(v.get('status')=='RUNNING' for v in state.values()):
        raise RuntimeError('Existing running chains require explicit process reconciliation')
    pending=['scratch25','scratch100','baseline',*METHODS];active={}
    last_log=0
    while pending or active:
        seal_ready_methods()
        for name in list(active):
            job=active[name];code=job['process'].poll()
            if code is None:continue
            job['log'].close();state[name].update(status='COMPLETE' if code==0 else 'FAILED',exit=code,ended=time.time())
            write_json(state_path,state);del active[name]
            print(json.dumps(dict(stage='chain-finished',name=name,exit=code)),flush=True)
        for name in list(pending):
            if state.get(name,{}).get('status')=='COMPLETE':pending.remove(name);continue
            if state.get(name,{}).get('status')=='FAILED':pending.remove(name);continue
            method='baseline' if name.startswith('scratch') else name
            if not (ROOT/'teacher'/method/'index.json').exists():continue
            allowed,free=resources(active)
            if len(active)>=MAX_JOBS or not allowed:break
            stream=(LOG/f'train-chain-{name}.log').open('a')
            proc=subprocess.Popen(['bash','scripts/kt_train_chain.sh',name],cwd=REPO,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            active[name]=dict(process=proc,log=stream);pending.remove(name)
            state[name]=dict(status='RUNNING',pid=proc.pid,started=time.time(),reserve_gib=RESERVE_GIB)
            write_json(state_path,state)
            print(json.dumps(dict(stage='chain-started',name=name,pid=proc.pid,gpu_free_gib=free)),flush=True)
            time.sleep(5)
        if time.time()-last_log>300:
            print(json.dumps(dict(stage='parallel-queue-status',active=list(active),pending=pending)),flush=True);last_log=time.time()
        time.sleep(15)
    failed=[name for name,value in state.items() if value['status']=='FAILED']
    if failed:raise RuntimeError(f'Experiment chains failed without changing training settings: {failed}')
    print('ALL_PATCH_ALIGNMENT_EXPERIMENTS_COMPLETE',flush=True)


if __name__=='__main__':main()
