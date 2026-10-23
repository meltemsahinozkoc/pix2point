"""Exploratory fixed-block 2x2 frozen-index G2/G3 replay interactions.

Designed AFTER inspecting initial seed0 NN versus CC fixed-block sample
accuracy. This is not a prespecified primary analysis or a full-validation
result. Mixed cells freeze indices from original clean/noisy paths; they do NOT
recompute downstream graphs after changing an upstream graph.

Every cell uses the SAME corrupted RGB input, checkpoint and unchanged G1.
First letter selects G2 source, second G3 source: N=noisy-original path,
C=clean-original path. NN must exactly reproduce ordinary noisy logits; CC
must exactly reproduce existing full clean-graph replay logits and saved base
NN/CC pooled sample accuracies must reproduce before results are published.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime,timezone
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

sys.dont_write_bytecode=True
INTERNAL=Path(__file__).resolve().parent
LOCALITY_SHA256="0540c4ac47eb0028f15f1d3057d257fb33048493e88321ca33b940ef3b1330db"
CELLS=("NN","CN","NC","CC")
SCOPE="EXPLORATORY_FIXED_VALIDATION_BLOCK_FROZEN_INDEX_FACTORIAL: not full-validation results, an adaptive graph method, or causal proof"
DESIGN="Exploratory design chosen after inspecting initial seed0 ordinary-noisy versus full clean-graph replay sample accuracy; not prespecified primary analysis."


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")


def locality_helper():
    path=INTERNAL/"diagnose_locality.py"
    if sha256(path)!=LOCALITY_SHA256:
        raise ValueError("Frozen locality helper SHA changed; review before using this analysis")
    spec=importlib.util.spec_from_file_location("frozen_locality_for_replay",path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def index_sha(idx):
    header=json.dumps({"shape":list(idx.shape),"dtype":str(idx.dtype)},sort_keys=True).encode()
    return hashlib.sha256(header+idx.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.inference_mode()
def factorial_logits(model,clean_x,noisy_x):
    """Complete-index replay only; G3 never adapts to the mixed cell's features."""
    if model.training:
        raise ValueError("Model must be eval(): weights, BatchNorm buffers and dropout behavior stay fixed")
    if clean_x.shape!=noisy_x.shape or not torch.equal(clean_x[:,:3],noisy_x[:,:3]):
        raise ValueError("Matched clean/noisy inputs must preserve XYZ and shape exactly")
    _,clean=model.forward_with_graphs(clean_x)
    ordinary_noisy,noisy=model.forward_with_graphs(noisy_x)
    if not torch.equal(clean["layer1"],noisy["layer1"]):
        raise AssertionError("Clean/noisy G1 must be identical")
    legacy_cc,_=model.forward_with_graphs(noisy_x,graphs=clean)
    logits={}
    for cell in CELLS:
        mapping={"layer1":noisy["layer1"],
                 "layer2":(clean if cell[0]=="C" else noisy)["layer2"],
                 "layer3":(clean if cell[1]=="C" else noisy)["layer3"]}
        logits[cell],used=model.forward_with_graphs(noisy_x,graphs=mapping)
        if any(not torch.equal(used[layer],mapping[layer]) for layer in mapping):
            raise AssertionError("Complete graph mapping was not honored by fixed-index replay")
    if not torch.equal(logits["NN"],ordinary_noisy):
        raise AssertionError("NN fixed-index cell must exactly equal ordinary noisy logits")
    if not torch.equal(logits["CC"],legacy_cc):
        raise AssertionError("CC cell must exactly equal existing full clean-graph replay logits")
    identical=all(torch.equal(clean[layer],noisy[layer]) for layer in ("layer2","layer3"))
    if identical and any(not torch.equal(logits[cell],logits["NN"]) for cell in CELLS):
        raise AssertionError("Identical clean/noisy G2/G3 sources must produce identical cells")
    checks={"G1_clean_noisy_exact":True,"NN_ordinary_noisy_logits_exact":True,
            "CC_existing_full_replay_logits_exact":True,"complete_graph_mappings_honored":True,
            "all_G2_G3_source_indices_identical":identical,
            "source_graph_sha256":{source:{layer:index_sha(idx) for layer,idx in graphs.items()}
                                   for source,graphs in (("clean",clean),("noisy",noisy))}}
    return logits,checks


def confusions_for_cells(labels,logits):
    labels=np.asarray(labels,dtype=np.int64).reshape(-1)
    if labels.size==0 or np.any((labels<0)|(labels>=13)):
        raise ValueError("Require nonempty 13-class labels")
    result={}
    for cell in CELLS:
        predictions=logits[cell].argmax(1).detach().cpu().numpy().reshape(-1)
        if predictions.shape!=labels.shape:
            raise ValueError("Prediction/label point shape mismatch")
        result[cell]=np.bincount(13*labels+predictions,minlength=169).reshape(13,13)
    return result


def contrasts(metrics):
    """Metric-space descriptive contrasts in pp, without causal or CI claims."""
    result={}
    for field in ("mIoU","point_accuracy"):
        value={cell:100*metrics[cell][field] for cell in CELLS}
        result[field]={"G2_clean_at_noisy_G3_pp":value["CN"]-value["NN"],
                       "G3_clean_at_noisy_G2_pp":value["NC"]-value["NN"],
                       "joint_CC_minus_NN_pp":value["CC"]-value["NN"],
                       "interaction_CC_minus_CN_minus_NC_plus_NN_pp":value["CC"]-value["CN"]-value["NC"]+value["NN"]}
    return result


def base_accuracy_anchors(record,sigma,points):
    rows=[r for r in record["base_summary"]["rows"] if r["noise_std"]==sigma]
    if len(rows)!=3 or {r["layer"] for r in rows}!={"layer1","layer2","layer3"}:
        raise ValueError("Base diagnostic lacks one row per layer at requested noise severity")
    if any(r["sample_points"]!=points for r in rows):
        raise ValueError("Saved base sample point counts differ from selected blocks")
    anchors={}
    for cell,key in (("NN","diagnostic_noisy_accuracy"),("CC","diagnostic_oracle_accuracy")):
        values=[r[key] for r in rows]
        if any(not math.isfinite(v) or not 0<=v<=1 for v in values) or len(set(values))!=1:
            raise ValueError("Conflicting repeated base sample accuracy fields")
        anchors[cell]=values[0]
    return anchors


def run(diagnostics,device,output,noise_std=.10):
    output=Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Fresh output directory required: {output}")
    if not math.isfinite(noise_std) or noise_std<0:
        raise ValueError("Noise severity must be finite and nonnegative")
    local=locality_helper()
    records=[local.verify_input(path) for path in diagnostics]
    if not records:
        raise ValueError("At least one completed base diagnostic is required")
    keys=[(r["config"]["graph_mode"],r["config"]["seed"],r["config"]["label_fraction"]) for r in records]
    if len(set(keys))!=len(keys) or len({r["config"]["kind"] for r in records})!=1:
        raise ValueError("Duplicate condition or mixed real/synthetic input cohort")
    if len({r["selection_fingerprint"] for r in records})!=1 or len({local.digest(r["manifest"]) for r in records})!=1:
        raise ValueError("Input cohort must share exact saved blocks/raw IDs and validation manifest")
    for record in records:
        if noise_std not in record["provenance"]["noise_stds"] or "src/baseline/runner.py" not in record["current_source_sha256"]:
            raise ValueError("Requested noise severity or frozen metric helper is absent from base provenance")
    helpers=local.frozen_helpers()
    from baseline.runner import metric_summary
    target=torch.device(device)
    kind=records[0]["config"]["kind"]
    output.mkdir(parents=True,exist_ok=False)
    write_json(output/"run.json",dict(status="running",scope=SCOPE,kind=kind,design=DESIGN))
    try:
        provenance={"scope":SCOPE,"kind":kind,"design":DESIGN,"created_at_utc":datetime.now(timezone.utc).isoformat(),
                    "analysis_script_sha256":sha256(__file__),"frozen_locality_helper_sha256":LOCALITY_SHA256,
                    "device":str(target),"torch":str(torch.__version__),"numpy":np.__version__,"cuda_runtime":torch.version.cuda,
                    "noise_std":noise_std,"noise_seed":0,
                    "cell_definition":"First letter selects G2 source; second selects G3 source. N=noisy original path, C=clean original path. All four cells receive the SAME corrupted RGB and unchanged G1.",
                    "frozen_index_policy":"All G2/G3 source indices are computed once on their ORIGINAL clean/noisy paths. Mixed CN/NC cells NEVER recompute G3 after changing G2/intermediate features.",
                    "risk":"Mixed graph/feature compatibility and nonlinear network/metric responses are inseparable in these descriptive contrasts; no downstream-adaptation or general causal claim is supported.",
                    "aggregation":"Per-block confusion metrics and pooled confusion metrics are separate. Pooled mIoU is computed from summed confusions, never by averaging block mIoU. Models/budgets/seeds are never pooled together.",
                    "interaction_definition":"CC - CN - NC + NN on accuracy% or mIoU%, in percentage points; descriptive, not a significance test or effect decomposition.",
                    "base_anchor_policy":"NN and CC logits must reproduce ordinary noisy and existing full replay exactly; pooled NN/CC accuracy must equal saved base diagnostic values within absolute 1e-12.",
                    "inputs":[]}
        shutil.copyfile(__file__,output/"analysis_source.py")
        cache,verified_caches={},{}
        pooled_runs,block_results=[],[]
        for record in records:
            original=record["config"]
            key=(str(Path(original["data_root"]).resolve()),str(Path(original["cache_root"]).resolve()),
                 original["num_points"],original["block_size"],record["selection_fingerprint"])
            if key not in cache:
                cache[key]=local.prepare_blocks(record,helpers,verified_caches)
            normalized,blocks=cache[key]
            config=dict(normalized);config.update(original)
            for field in ("data_root","cache_root"):
                config[field]=str(helpers["nas_path"](config[field]))
            for room_id,embedded in record["provenance"]["room_metadata"].items():
                metadata_file=helpers["nas_path"](config["cache_root"])/"rooms"/room_id/"metadata.json"
                if sha256(metadata_file)!=embedded["metadata_sha256"] or json.loads(metadata_file.read_bytes())!=embedded["metadata"]:
                    raise ValueError("Shared fixed block cache metadata changed")
            points=len(blocks)*config["num_points"]
            anchors=base_accuracy_anchors(record,noise_std,points)
            saved=torch.load(record["checkpoint"],map_location="cpu",weights_only=True)
            helpers["base"]._validate_checkpoint(saved,config,record["manifest"],record["provenance"]["manifest_sha256"])
            if saved["epoch"]!=record["provenance"]["checkpoint_epoch"]:
                raise ValueError("Checkpoint epoch/base provenance mismatch")
            model=helpers["model"](k=config["k"],emb_dims=config["emb_dims"],dropout=config["dropout"],
                                    graph_mode=config["graph_mode"],geometry_k=config["geometry_k"])
            model.load_state_dict(saved["model"],strict=True);model.to(target).eval()
            identity={"graph_mode":config["graph_mode"],"seed":config["seed"],"label_fraction":config["label_fraction"],
                      "noise_std":noise_std,"noise_seed":0,"checkpoint_sha256":record["provenance"]["checkpoint_sha256"],
                      "selection_fingerprint":record["selection_fingerprint"],"base_directory":record["directory"]}
            pooled={cell:np.zeros((13,13),dtype=np.int64) for cell in CELLS}
            checks=[]
            for block in blocks:
                clean=helpers["to_model_input"](block["features"]).to(target)
                features=block["features"].copy()
                features[:,3:]=np.clip(features[:,3:]+noise_std*block["unit_noise"],0.,1.)
                noisy=helpers["to_model_input"](features).to(target)
                logits,block_checks=factorial_logits(model,clean,noisy)
                confusion=confusions_for_cells(block["labels"],logits)
                metrics={cell:metric_summary(confusion[cell]) for cell in CELLS}
                if any(m["counted_points"]!=config["num_points"] for m in metrics.values()):
                    raise AssertionError("A factorial cell changed the fixed block point set")
                for cell in CELLS:
                    pooled[cell]+=confusion[cell]
                block_results.append({**identity,"room_id":block["room_id"],"evaluation_block_ordinal":block["ordinal"],
                    "raw_ids_sha256":block["raw_ids_sha256"],"sample_points":config["num_points"],
                    "conditions":metrics,"contrasts_pp":contrasts(metrics),"invariants":block_checks})
                checks.append(block_checks)
            metrics={cell:metric_summary(pooled[cell]) for cell in CELLS}
            if any(m["counted_points"]!=points for m in metrics.values()):
                raise AssertionError("Pooled factorial cell point counts changed")
            for cell in ("NN","CC"):
                if not math.isclose(metrics[cell]["point_accuracy"],anchors[cell],rel_tol=0.,abs_tol=1e-12):
                    raise AssertionError(f"{cell} pooled accuracy does not reproduce saved base diagnostic; do not interpret mixed cells")
            pooled_runs.append({**identity,"blocks":len(blocks),"sample_points":points,"conditions":metrics,
                "contrasts_pp":contrasts(metrics),"saved_base_accuracy":anchors,
                "invariants":{"all_blocks_G1_exact":True,"all_blocks_NN_exact":True,"all_blocks_CC_exact":True,
                              "saved_base_NN_CC_accuracy_reproduced":True,
                              "blocks_with_identical_G2_G3_sources":sum(c["all_G2_G3_source_indices_identical"] for c in checks)}})
            provenance["inputs"].append({**identity,"input_sha256":record["input_sha256"],"checkpoint_epoch":saved["epoch"],
                "source_sha256":record["current_source_sha256"],
                "room_metadata_sha256":{room:v["metadata_sha256"] for room,v in record["provenance"]["room_metadata"].items()}})
            print(f"factorial complete {config['graph_mode']} seed={config['seed']} labels={config['label_fraction']}",flush=True)
            del model,saved,logits
        write_json(output/"provenance.json",provenance)
        write_json(output/"per_block.json",dict(scope=SCOPE,kind=kind,design=DESIGN,blocks=block_results))
        write_json(output/"summary.json",dict(scope=SCOPE,kind=kind,design=DESIGN,pooled_runs=pooled_runs))
        flat,flat_contrasts=[],[]
        for run_record in pooled_runs:
            shared={k:run_record[k] for k in ("graph_mode","seed","label_fraction","noise_std","noise_seed","sample_points","blocks","checkpoint_sha256","selection_fingerprint")}
            for cell in CELLS:
                metric=run_record["conditions"][cell]
                flat.append({**shared,"cell":cell,"miou_pct":100*metric["mIoU"],"accuracy_pct":100*metric["point_accuracy"],"miou_class_count":metric["miou_class_count"]})
            for metric,values in run_record["contrasts_pp"].items():
                flat_contrasts.append({**shared,"metric":metric,**values})
        for name,rows in (("pooled.csv",flat),("contrasts.csv",flat_contrasts)):
            with (output/name).open("w",newline="") as stream:
                writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        lines=["# Exploratory frozen-index replay interactions", "",DESIGN,"",SCOPE,"",provenance["cell_definition"],
               provenance["frozen_index_policy"],provenance["risk"],provenance["aggregation"],"",
               "| Policy | Labels | Seed | Cell | Points | Pooled accuracy % | Pooled mIoU % | IoU classes |",
               "|---|---|---|---|---:|---:|---:|---:|"]
        for row in flat:
            lines.append(f"| {row['graph_mode']} | {row['label_fraction']:.0%} | {row['seed']} | {row['cell']} | {row['sample_points']} | {row['accuracy_pct']:.6f} | {row['miou_pct']:.6f} | {row['miou_class_count']} |")
        lines += ["", "Interaction = CC − CN − NC + NN, in pp. Per-block contrasts are stored separately; no uncertainty/significance claim is made.","",
                  "| Policy | Labels | Seed | Metric | CN − NN pp | NC − NN pp | CC − NN pp | Interaction pp |",
                  "|---|---|---|---|---:|---:|---:|---:|"]
        for row in flat_contrasts:
            lines.append(f"| {row['graph_mode']} | {row['label_fraction']:.0%} | {row['seed']} | {row['metric']} | {row['G2_clean_at_noisy_G3_pp']:.6f} | {row['G3_clean_at_noisy_G2_pp']:.6f} | {row['joint_CC_minus_NN_pp']:.6f} | {row['interaction_CC_minus_CN_minus_NC_plus_NN_pp']:.6f} |")
        if kind=="SYNTHETIC_SMOKE":
            lines.insert(0,"SYNTHETIC FIXTURE — NOT REAL EXPERIMENT RESULTS")
        (output/"REPORT.md").write_text("\n".join(lines)+"\n")
        write_json(output/"run.json",dict(status="complete",scope=SCOPE,kind=kind,design=DESIGN,inputs=len(records),blocks=len(block_results)))
        return output
    except Exception as exc:
        write_json(output/"run.json",dict(status="failed",scope=SCOPE,kind=kind,design=DESIGN,error=str(exc)))
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics",type=Path,nargs="+",required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--noise-std",type=float,default=.10,help="Must already exist in completed base diagnostic; default .10")
    parser.add_argument("--output",type=Path,required=True,help="Fresh directory")
    args=parser.parse_args(argv)
    try:
        result=run(args.diagnostics,args.device,args.output,args.noise_std)
    except (ValueError,KeyError,OSError,AssertionError) as exc:
        parser.error(str(exc))
    print(result)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
