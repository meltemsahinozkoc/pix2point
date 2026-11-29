"""Publish verified future-method targets while briefly pausing their CPU owner."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import time

from aligned_data.config import sha256, object_sha256, write_json
from aligned_data.cache import AlignedTeacherCache
from patch_alignment.targets import METHODS, policy_for
from kt_prepare_geometry import ROOT, LOG
from kt_parallel_large_gpu import ROOM, STAGING


def identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if fields[0]=='Z' else fields[19]
    except FileNotFoundError:return None


def may_publish(method, verified_methods, producer_alive):
    # The original CPU owner visits METHODS strictly in order. If any earlier
    # method is unfinished it cannot yet be inspecting/writing this destination.
    return not producer_alive or any(m not in verified_methods for m in METHODS[:METHODS.index(method)])


def rebase(staging, destination):
    meta=json.loads((staging/'metadata.json').read_text())
    meta['config']['output_root']=str(destination.resolve())
    meta['config_sha256']=object_sha256(meta['config'])
    write_json(staging/'metadata.json',meta)
    proof=json.loads((staging/'verification.json').read_text())
    proof['metadata_sha256']=sha256(staging/'metadata.json')
    write_json(staging/'verification.json',proof)


@contextmanager
def paused_owner(pid, expected):
    stopped=False;lock=None
    try:
        if identity(pid)==expected:
            command=Path(f'/proc/{pid}/cmdline').read_bytes()
            if b'kt_large_variants.py' not in command:raise RuntimeError('CPU owner command differs')
            os.kill(pid,signal.SIGSTOP);stopped=True
            for _ in range(150):
                if identity(pid)!=expected:break
                state=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[0]
                if state=='T':break
                time.sleep(.02)
            else:raise RuntimeError('Could not pause CPU owner')
            yield identity(pid)==expected
        else:
            lock=(ROOT/'variant-locks'/(ROOM.replace('/','_')+'.lock')).open('a')
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            yield False
    finally:
        if stopped and identity(pid)==expected:os.kill(pid,signal.SIGCONT)
        if lock is not None:lock.close()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--producer-pid',type=int,required=True)
    parser.add_argument('--producer-start',required=True);args=parser.parse_args()
    lock=(LOG/'publish-large-gpu.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    done=set();validated=set()
    while len(done)<2:
        for method in ('patch_reliability','joint'):
            if method in done:continue
            destination=ROOT/'teacher'/method/ROOM
            if (destination/'verification.json').is_file():
                done.add(method);continue
            ready=LOG/f'parallel-large-gpu-{method}-ready.json'
            if not ready.is_file():continue
            staging=STAGING/method/ROOM
            if method not in validated:
                meta=json.loads((staging/'metadata.json').read_text())
                proof=json.loads((staging/'verification.json').read_text())
                if (proof.get('status')!='PASS' or proof['metadata_sha256']!=sha256(staging/'metadata.json')
                        or meta['patch_alignment']!=policy_for(method)):
                    raise ValueError('Staged verification/policy differs')
                AlignedTeacherCache(staging,room_cache=ROOT/'room_arrays'/ROOM).validate_artifacts()
                rebase(staging,destination);validated.add(method)
            with paused_owner(args.producer_pid,args.producer_start) as alive:
                verified={m for m in METHODS if (ROOT/'teacher'/m/ROOM/'verification.json').is_file()}
                if method in verified:done.add(method);continue
                if not may_publish(method,verified,alive) or destination.exists():continue
                destination.parent.mkdir(parents=True,exist_ok=True)
                staging.rename(destination)
                write_json(LOG/f'parallel-large-gpu-{method}-published.json',dict(
                    status='PUBLISHED',method=method,root=str(destination),cpu_producer_preserved=True))
                print(json.dumps(dict(stage='parallel-large-gpu-published',method=method)),flush=True)
                done.add(method)
        time.sleep(15)
    print('PARALLEL_LARGE_GPU_PUBLICATION_COMPLETE',flush=True)


if __name__=='__main__':main()
