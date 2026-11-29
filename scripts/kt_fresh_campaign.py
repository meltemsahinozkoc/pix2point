"""Fresh, dependency-aware training campaign; never resumes an old checkpoint."""
import fcntl
import json
import os
import shlex
from pathlib import Path
import subprocess
import time
from aligned_data.config import write_json
from patch_alignment.targets import METHODS
from kt_parallel_train import resources,seal_ready_methods,REPO,ROOT,LOG

TAG='fresh20261108'
CONFIG=REPO/'configs_exp'/('kt_full_'+TAG)
OUTPUT=LOG/TAG
MAX_TRAIN_JOBS=7


def create_configs():
    CONFIG.mkdir(parents=True,exist_ok=True);OUTPUT.mkdir(parents=True,exist_ok=True)
    old=REPO/'configs_exp/kt_full'
    for method in ('baseline',*METHODS):
        for budget in (25,100):
            source=old/(f'label{budget}.env' if method=='baseline' else f'{method}{budget}.env')
            text=source.read_text().replace('full-main61549c9-area5-',f'full-main61549c9-{TAG}-area5-')
            text+='\nENABLE_AMP=0\nPIX2POINT_LOCAL_CACHE_ROOT=/home/work/pix2point_local_cache_61549c9\n'
            target=CONFIG/f'{method}{budget}.env'
            if target.exists() and target.read_text()!=text:raise ValueError(f'Fresh configuration differs: {target}')
            target.write_text(text)
    text=(CONFIG/'baseline25.env').read_text().replace(f'{TAG}-area5-label25-subset0-seed0',
        f'{TAG}-area5-label25-subset0-seed0-amp-fp16').replace('ENABLE_AMP=0','ENABLE_AMP=1')
    (CONFIG/'amp25.env').write_text(text)
    # Independent 30-epoch schedules, never a truncated 70-epoch trajectory.
    for key, source in [('fp32_30_25','baseline25'),('amp30_25','amp25')]:
        text=(CONFIG/(source+'.env')).read_text().replace('SUPERVISED_EPOCHS=70','SUPERVISED_EPOCHS=30')
        text='\n'.join(line[:-1]+'-epoch30"' if line.startswith('RUN_NAME="') else line for line in text.splitlines())+'\n'
        (CONFIG/(key+'.env')).write_text(text)
    # Preserve the interrupted 100% scratch output, using a new directory later.
    text=(CONFIG/'baseline100.env').read_text()
    text='\n'.join(line[:-1]+'-after25"' if line.startswith('RUN_NAME="') else line for line in text.splitlines())+'\n'
    (CONFIG/'baseline100_after25.env').write_text(text)
    # New run directories preserve the cancelled per-epoch-validation cohort.
    for method in ('baseline', *METHODS):
        text=(CONFIG/f'{method}100.env').read_text()
        text='\n'.join(line[:-1]+'-postval10"' if line.startswith('RUN_NAME="') else line
                       for line in text.splitlines())+'\nPOST_TRAIN_VAL_INTERVAL=10\n'
        target=CONFIG/f'{method}100_postval10.env'
        if target.exists() and target.read_text()!=text:raise ValueError(f'Configuration differs: {target}')
        target.write_text(text)
    # One controlled horizon ablation: same teacher, seed and supervised budget.
    text=(CONFIG/'baseline25.env').read_text().replace('DISTILL_EPOCHS=47','DISTILL_EPOCHS=70')
    text='\n'.join(line[:-1]+'-distill70"' if line.startswith('RUN_NAME="') else line for line in text.splitlines())+'\n'
    (CONFIG/'baseline_d70_25.env').write_text(text)


def definitions():
    jobs={}
    def add(name,stage,config,method,deps=()):
        jobs[name]=dict(stage=stage,config=config,method=method,deps=list(deps),
                       evaluation=stage.startswith('evaluate-'))
        if jobs[name]['evaluation']:jobs[name]['checkpoint_selection']='last'
    # These independent jobs are all eligible immediately when their targets exist.
    for budget in (25,100):
        key=f'scratch{budget}'
        config='baseline100_postval10.env' if budget==100 else 'baseline25.env'
        add(key,'scratch',config,'baseline')
        add(key+'.eval_last','evaluate-scratch',config,'baseline',(key,))
    for method in ('baseline',*METHODS):
        distill=method+'.distill'
        add(distill,'distill',f'{method}25.env',method)
        for budget in (25,100):
            fine=f'{method}.finetune{budget}'
            config=f'{method}100_postval10.env' if budget==100 else f'{method}{budget}.env'
            add(fine,'finetune',config,method,(distill,))
            add(fine+'.eval_last','evaluate-finetune',config,method,(fine,))
    add('amp25','scratch','amp25.env','baseline')
    add('amp25.eval_last','evaluate-scratch','amp25.env','baseline',('amp25',))
    for key in ('fp32_30_25','amp30_25'):
        add(key,'scratch',key+'.env','baseline')
        add(key+'.eval_last','evaluate-scratch',key+'.env','baseline',(key,))
    add('baseline_d70.distill','distill','baseline_d70_25.env','baseline')
    add('baseline_d70.finetune25','finetune','baseline_d70_25.env','baseline',('baseline_d70.distill',))
    add('baseline_d70.finetune25.eval_last','evaluate-finetune','baseline_d70_25.env','baseline',('baseline_d70.finetune25',))
    # Core 25% comparison is complete; the optional D70 ablation may continue
    # alongside 100% jobs at the user's request.
    phase25=[n for n,j in jobs.items() if j['evaluation'] and '100' not in n
             and not n.startswith('baseline_d70.')]
    for name,job in jobs.items():
        if '100' in name and not job['evaluation']:
            job['deps']+=phase25
    order=['scratch25.eval_last','amp25.eval_last','fp32_30_25.eval_last','amp30_25.eval_last',
           'baseline_d70.distill','scratch100','baseline.finetune100','joint.finetune100',
           'consistency.finetune100','random.finetune100','bilinear.finetune100','patch_reliability.finetune100',
           'scratch25','baseline.distill','random.distill','consistency.distill','amp25','fp32_30_25','amp30_25']
    order+=list(jobs)
    return {name:jobs[name] for name in dict.fromkeys(order)}


def process_identity(pid):
    try:
        fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
        return None if fields[0]=='Z' else fields[19]
    except FileNotFoundError:return None


def prioritize_evaluations(names,jobs):
    # Use the next available slot for a ready final evaluation, so a new long
    # 100% training run cannot postpone an already-completed model's results.
    return sorted(names,key=lambda name:not jobs[name]['evaluation'])


class AdoptedProcess:
    """Observe an unchanged live trainer; adopting a controller never resumes training."""
    def __init__(self,pid,name,job):
        self.pid=pid;self.name=name;self.job=job;self.identity=process_identity(pid)
        if self.identity is None:raise RuntimeError(f'Cannot adopt missing process {pid}')
        command=Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0',b' ')
        if b'kt_fresh_stage.sh' not in command or job['config'].encode() not in command or os.getpgid(pid)!=pid:
            raise RuntimeError(f'Process ownership mismatch: {name}/{pid}')
        self.code=None

    def poll(self):
        if self.code is not None:return self.code
        if process_identity(self.pid)==self.identity:return None
        # No inherited waitpid status: require the complete final checkpoint and
        # normal trainer completion log instead of treating disappearance as success.
        config=CONFIG/self.job['config'];stage=self.job['stage']
        probe="""import json,os,sys,torch
from pathlib import Path
stage=sys.argv[1]
epochs=int(os.environ['DISTILL_EPOCHS' if stage=='distill' else 'SUPERVISED_EPOCHS'])
root=Path(os.environ['DB_ROOT'])/'pix2point-runs'/os.environ['RUN_NAME']/stage
checkpoint=torch.load(root/'model/model_last.pth',map_location='cpu',weights_only=False)
assert checkpoint['epoch']==epochs,(checkpoint['epoch'],epochs)
if stage=='distill':
 encoder=torch.load(root/'model/encoder_last.pth',map_location='cpu',weights_only=False)
 assert encoder['meta']['epoch']==epochs
text=Path(sys.argv[2]).read_text(errors='replace')
assert 'Traceback (most recent call last)' not in text
assert f'Train: [{epochs}/{epochs}]' in text
if stage=='distill':assert 'Saved encoder checkpoint:' in text
elif os.environ.get('POST_TRAIN_VAL_INTERVAL'):
 receipt=json.loads((root/'deferred-validation.json').read_text())
 assert receipt['status']=='COMPLETE'
 assert [row['epoch'] for row in receipt['epochs']]==list(range(int(os.environ['POST_TRAIN_VAL_INTERVAL']),epochs+1,int(os.environ['POST_TRAIN_VAL_INTERVAL'])))
else:assert (root/'model/model_best.pth').is_file()
print('ADOPTED_TRAINING_COMPLETION_VERIFIED',stage,epochs)
"""
        command='set -a; source '+shlex.quote(str(config))+'; set +a; "$TRAIN_PYTHON" -c '+shlex.quote(probe)+' '+shlex.quote(stage)+' '+shlex.quote(str(OUTPUT/(self.name+'.log')))
        result=subprocess.run(['bash','-c',command],cwd=REPO)
        self.code=0 if result.returncode==0 else 1
        return self.code


def main():
    create_configs();jobs=definitions()
    if '--prepare' in os.sys.argv:
        write_json(OUTPUT/'plan.json',dict(tag=TAG,jobs=jobs,training_jobs=sum(not j['evaluation'] for j in jobs.values()),
            evaluation_jobs=sum(j['evaluation'] for j in jobs.values()),resume=False))
        print('FRESH_CONFIGS_AND_PLAN_READY',len(jobs),flush=True);return
    lock=(OUTPUT/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state_path=OUTPUT/'state.json'
    state=json.loads(state_path.read_text()) if state_path.exists() else {}
    if any(row.get('status')=='RUNNING' for row in state.values()) and '--adopt-running' not in os.sys.argv:
        raise RuntimeError('Reconcile live fresh jobs before restarting the campaign controller')
    active={};prepared=set();last_log=0
    for name,row in state.items():
        if row.get('status')=='RUNNING':
            if row['config']!=str(CONFIG/jobs[name]['config']):raise RuntimeError('Adoption configuration changed')
            active[name]=dict(process=AdoptedProcess(row['pid'],name,jobs[name]),log=None)
            row['controller_adopted']=True
            print(json.dumps(dict(stage='adopted-unchanged-live-training',name=name,pid=row['pid'])),flush=True)
    write_json(state_path,state)
    while True:
        seal_ready_methods()
        for name in list(active):
            row=active[name];code=row['process'].poll()
            if code is None:continue
            if row['log'] is not None:row['log'].close()
            state[name].update(status='COMPLETE' if code==0 else 'FAILED',exit=code,ended=time.time())
            write_json(state_path,state);del active[name]
            print(json.dumps(dict(stage='fresh-job-finished',name=name,exit=code)),flush=True)
        eligible=[]
        for name,job in jobs.items():
            if name in state:continue
            if any(state.get(d,{}).get('status')!='COMPLETE' for d in job['deps']):continue
            if not (ROOT/'teacher'/job['method']/'index.json').is_file():continue
            if job['evaluation'] and any(jobs[n]['evaluation'] for n in active):continue
            eligible.append(name)
        # Running evaluations were already filtered; other training stays eligible.
        for name in prioritize_evaluations(eligible,jobs):
            job=jobs[name]
            if len(active)>=MAX_TRAIN_JOBS+1:break
            if not job['evaluation'] and sum(not jobs[n]['evaluation'] for n in active)>=MAX_TRAIN_JOBS:continue
            if job['evaluation'] and any(jobs[n]['evaluation'] for n in active):continue
            allowed,free=resources(active)
            if not allowed:break
            config=CONFIG/job['config']
            if config not in prepared:
                subprocess.run(['bash','scripts/run_cached_pipeline.sh','split','--config',str(config)],cwd=REPO,check=True)
                prepared.add(config)
            stream=(OUTPUT/(name+'.log')).open('a')
            process=subprocess.Popen(['bash','scripts/kt_fresh_stage.sh',job['stage'],str(config)],cwd=REPO,
                stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
            active[name]=dict(process=process,log=stream)
            state[name]=dict(status='RUNNING',pid=process.pid,started=time.time(),stage=job['stage'],
                            config=str(config),resume=False)
            if job['evaluation']:state[name]['checkpoint_selection']='last'
            write_json(state_path,state)
            print(json.dumps(dict(stage='fresh-job-started',name=name,pid=process.pid,gpu_free_gib=free)),flush=True)
            time.sleep(5)
        blocked=[name for name,j in jobs.items() if name not in state and any(state.get(d,{}).get('status') in ('FAILED','BLOCKED') for d in j['deps'])]
        for name in blocked:state[name]=dict(status='BLOCKED',reason='upstream job failed')
        if blocked:write_json(state_path,state)
        if len(state)==len(jobs) and not active:break
        if time.time()-last_log>300:
            print(json.dumps(dict(stage='fresh-status',active=list(active),completed=[n for n,s in state.items() if s['status']=='COMPLETE'],
                waiting=[n for n in jobs if n not in state])),flush=True);last_log=time.time()
        time.sleep(15)
    if any(s['status']!='COMPLETE' for s in state.values()):raise RuntimeError('Fresh campaign has failed or blocked stages; inspect state.json')
    write_json(OUTPUT/'complete.json',dict(status='COMPLETE',jobs=len(jobs),resume=False))
    print('FRESH_CAMPAIGN_ALL_TRAINING_AND_EVALUATION_COMPLETE',flush=True)


if __name__=='__main__':main()
