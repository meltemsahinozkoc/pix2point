"""KT2 queue for the three follow-up methods (rgbd_guided, relation, region).

Order: preprocessing (rgbd_guided targets + SLIC regions, sharded) -> seal ->
splits; per method distill -> finetune25 -> evaluate; every finetune100 waits
for all three 25% evaluations. Settings other than the method are copied from
the fresh20261108 baseline configs (47 distill / 70 supervised epochs, seed 0,
model_last evaluation on Area 5).
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

REPO = Path("/home/work/minki/pix2point_full_s3dis")
DB = Path("/home/work/minki/pix2point_data")
ROOT = DB / "full-main61549c9"
TAG = "followup20261119b"
CONFIG = REPO / "configs_exp" / f"kt2_{TAG}"
LOG = REPO / "logs" / TAG
TRAIN_PY = "/home/work/minki/pix2point_full_work/envs/train/bin/python"
PYLIBS = "/home/work/minki/pix2point_full_work/pylibs_followup"
SHARDS = 4
MAX_TRAIN = 3
NEED_GIB = 6.0
RAMP_GIB = 5.25
METHODS = {
    "relation": dict(index="baseline", split="area5-label{b}-subset0.json", needs=None,
                     extra="PA_FOLLOWUP=1\nPA_POINT_WEIGHT=1\nPA_RELATION_WEIGHT=1\n"),
    "rgbd": dict(index="rgbd_guided", split="area5-rgbd_guided-label{b}-subset0.json", needs="seal", extra=""),
    "region": dict(index="baseline", split="area5-label{b}-subset0.json", needs="seal",
                   extra=f"PA_FOLLOWUP=1\nPA_POINT_WEIGHT=0\nPA_REGION_WEIGHT=1\nPA_REGION_TAU=0.07\nPA_REGION_ROOT={ROOT}/regions/slidr_slic150\n"),
}


def run_name(method, budget):
    name = f"full-main61549c9-{TAG}-area5-{method}-label{budget}-subset0-seed0"
    return name + ("-postval10" if budget == 100 else "")


def config_text(method, budget):
    spec = METHODS[method]
    lines = [
        f"# KT2 follow-up {method}; settings copied from fresh20261108 baseline{budget}.",
        f'DB_ROOT="{DB}"', "PROTOCOL=area-holdout", "TEST_AREA=5", f"LABEL_PERCENT={budget}",
        "SUBSET_SEED=0", "SEED=0", 'WORK_ROOT="/home/work/minki/pix2point_full_work"', "GPU_ID=0",
        f'RUN_NAME="{run_name(method, budget)}"',
        "SYSTEM_PYTHON=/home/work/minki/envs/hw3_nmt_py311/bin/python",
        "PREP_PYTHON=/home/work/minki/pix2point_full_work/envs/prep/bin/python",
        f"TRAIN_PYTHON={TRAIN_PY}", "CUDA_HOME=/home/work/minki/pix2point_full_work/cuda-12.4",
    ]
    if budget == 100:
        lines.append(f"DISTILLED_ENCODER={DB}/pix2point-runs/{run_name(method, 25)}/distill/model/encoder_last.pth")
    lines += [
        "DISTILL_EPOCHS=47", "SUPERVISED_EPOCHS=70", "BATCH_SIZE=8", "NPOINTS=4096", "NUM_WORKERS=4",
        "VAL_BATCH_SIZE=2", "EVAL_MAX_POINTS=4096", "EVAL_SPLIT=test",
        f'S3DIS_RAW_ROOT="{DB}/S3DIS/Stanford3dDataset_v1.2"', f'REGISTERED_ROOT="{DB}/Stanford2D3DS"',
        f'S3DIS_CACHE_ROOT="{ROOT}/room_arrays"', f'ALIGNED_INDEX="{ROOT}/teacher/{spec["index"]}/index.json"',
        f'S3DIS_SPLIT="{ROOT}/splits/{spec["split"].format(b=budget)}"', "", "ENABLE_AMP=0",
        "PIX2POINT_LOCAL_CACHE_ROOT=/home/work/pix2point_local_cache_61549c9",
    ]
    if budget == 100:
        lines.append("POST_TRAIN_VAL_INTERVAL=10")
    return "\n".join(lines) + "\n" + spec["extra"]


def write_configs():
    CONFIG.mkdir(parents=True, exist_ok=True)
    for method in METHODS:
        for budget in (25, 100):
            path, text = CONFIG / f"{method}{budget}.env", config_text(method, budget)
            if path.exists() and path.read_text() != text:
                raise ValueError(f"Configuration differs: {path}")
            path.write_text(text)


def jobs():
    table = {}
    evals25 = [f"{m}.finetune25.eval" for m in METHODS]
    for method, spec in METHODS.items():
        deps = [spec["needs"]] if spec["needs"] else []
        if method == "rgbd":
            deps = ["split"]
        table[f"{method}.distill"] = dict(stage="distill", config=f"{method}25.env", deps=deps)
        table[f"{method}.finetune25"] = dict(stage="finetune", config=f"{method}25.env", deps=[f"{method}.distill"])
        table[f"{method}.finetune25.eval"] = dict(stage="evaluate-finetune", config=f"{method}25.env",
                                                 deps=[f"{method}.finetune25"])
        table[f"{method}.finetune100"] = dict(stage="finetune", config=f"{method}100.env",
                                             deps=[f"{method}.distill", *evals25])
        table[f"{method}.finetune100.eval"] = dict(stage="evaluate-finetune", config=f"{method}100.env",
                                                  deps=[f"{method}.finetune100"])
    return table


def free_gib():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"], text=True)
    return float(out.split()[0]) / 1024


def log(**row):
    row["time"] = time.strftime("%Y-%m-%d %H:%M:%S")
    print(json.dumps(row), flush=True)


def save(state):
    tmp = LOG / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(LOG / "state.json")


def main():
    LOG.mkdir(parents=True, exist_ok=True)
    write_configs()
    table = jobs()
    state = json.loads((LOG / "state.json").read_text()) if (LOG / "state.json").exists() else {}
    stale = [n for n, row in state.items() if row.get("status") == "RUNNING"]
    if stale and "--reconcile" not in sys.argv:
        raise SystemExit("A previous controller left RUNNING jobs; rerun with --reconcile after checking they are gone")
    for name in stale:
        # The container that ran these is gone. Training stages with a saved
        # checkpoint resume from it; everything else reruns from the start.
        job = table.get(name)
        ckpt = None
        if job is not None and job["stage"] in ("distill", "finetune"):
            method, budget = name.split(".")[0], (100 if job["config"].endswith("100.env") else 25)
            ckpt = DB / "pix2point-runs" / run_name(method, budget) / job["stage"] / "model" / "model_last.pth"
        if ckpt is not None and ckpt.is_file():
            state[name] = dict(state[name], status="RESUME", reconciled=time.time(), checkpoint=str(ckpt))
        else:
            state[name] = dict(state[name], status="RERUN")
            del state[name]
        log(stage="reconciled", name=name, status=state.get(name, {}).get("status", "RERUN"))
    save(state)
    env = dict(os.environ, PYTHONPATH=f"{REPO}/src", CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="2",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NO_ALBUMENTATIONS_UPDATE="1", WANDB_MODE="offline")
    prep_env = dict(env, PYTHONPATH=f"{REPO}/src:{PYLIBS}", OMP_NUM_THREADS="1")
    active = {}
    if state.get("seal", {}).get("status") != "COMPLETE":
        for shard in range(SHARDS):
            name = f"prep{shard}"
            if state.get(name, {}).get("status") == "COMPLETE":
                continue
            stream = (LOG / f"{name}.log").open("a")
            proc = subprocess.Popen([TRAIN_PY, "-u", "scripts/followup_prepare.py", "run", "--shard", str(shard),
                                     "--shards", str(SHARDS)], cwd=REPO, env=prep_env, stdout=stream, stderr=subprocess.STDOUT)
            active[name] = (proc, stream)
            state[name] = dict(status="RUNNING", pid=proc.pid, started=time.time())
        save(state)
    last_launch = 0.0
    while True:
        for name in list(active):
            proc, stream = active[name]
            code = proc.poll()
            if code is None:
                continue
            stream.close()
            del active[name]
            state[name].update(status="COMPLETE" if code == 0 else "FAILED", exit=code, ended=time.time())
            save(state)
            log(stage="finished", name=name, exit=code)
        prep_done = all(state.get(f"prep{s}", {}).get("status") == "COMPLETE" for s in range(SHARDS))
        if prep_done and "seal" not in state:
            code = subprocess.run([TRAIN_PY, "scripts/followup_prepare.py", "seal"], cwd=REPO, env=prep_env,
                                  stdout=(LOG / "seal.log").open("a"), stderr=subprocess.STDOUT).returncode
            state["seal"] = dict(status="COMPLETE" if code == 0 else "FAILED", exit=code, ended=time.time())
            save(state); log(stage="seal", exit=code)
        if state.get("seal", {}).get("status") == "COMPLETE" and "split" not in state:
            codes = []
            for budget in (25, 100):
                codes.append(subprocess.run(["bash", "scripts/run_cached_pipeline.sh", "split", "--config",
                                             str(CONFIG / f"rgbd{budget}.env")], cwd=REPO, env=env,
                                            stdout=(LOG / "split.log").open("a"), stderr=subprocess.STDOUT).returncode)
            state["split"] = dict(status="COMPLETE" if not any(codes) else "FAILED", exit=codes, ended=time.time())
            save(state); log(stage="split", exit=codes)
        training = sum(1 for n in active if n in table and table[n]["stage"] != "evaluate-finetune")
        evaluating = any(n in table and table[n]["stage"] == "evaluate-finetune" for n in active)
        for name, job in table.items():
            row = state.get(name)
            if name in active or (row is not None and row.get("status") != "RESUME"):
                continue
            resume = row is not None
            if any(state.get(d, {}).get("status") != "COMPLETE" for d in job["deps"]):
                continue
            is_eval = job["stage"] == "evaluate-finetune"
            if is_eval and evaluating:
                continue
            if not is_eval:
                if training >= MAX_TRAIN:
                    continue
                if time.time() - last_launch < 180 and free_gib() < NEED_GIB + RAMP_GIB:
                    continue
                if free_gib() < NEED_GIB:
                    continue
            stream = (LOG / f"{name}.log").open("a")
            if resume:  # same settings receipt and run directory; continues from model_last.pth
                command = ["bash", "scripts/run_cached_pipeline.sh", job["stage"], "--config",
                           str(CONFIG / job["config"]), "--resume"]
            else:
                command = ["bash", "scripts/kt_fresh_stage.sh", job["stage"], str(CONFIG / job["config"])]
            proc = subprocess.Popen(command, cwd=REPO, env=env, stdout=stream, stderr=subprocess.STDOUT)
            active[name] = (proc, stream)
            previous = dict(row) if resume else None
            state[name] = dict(status="RUNNING", pid=proc.pid, stage=job["stage"], config=job["config"],
                               started=time.time(), resumed=resume, interrupted_run=previous)
            save(state); log(stage="launched", name=name, pid=proc.pid, resumed=resume)
            if is_eval:
                evaluating = True
            else:
                training += 1
                last_launch = time.time()
        dead = {n for n, row in state.items() if row.get("status") == "FAILED"}
        if any(state.get(f"prep{s}", {}).get("status") == "FAILED" for s in range(SHARDS)):
            dead.add("seal")
        if "seal" in dead:
            dead.add("split")
        changed = True
        while changed:
            changed = False
            for n, j in table.items():
                if n not in dead and any(d in dead for d in j["deps"]):
                    dead.add(n); changed = True
        remaining = [n for n in table if state.get(n, {}).get("status") != "COMPLETE" and n not in dead]
        if not active and not remaining:
            log(stage="queue-finished", failed_or_blocked=sorted(dead))
            break
        time.sleep(30)


if __name__ == "__main__":
    sys.exit(main())
