"""Supplementary fixed-block graph locality; not a robustness benchmark.

Replay completed base graph diagnostics on their EXACT saved full-block raw
point IDs. Report nonself edge membership in the same frozen knn(XYZ,64)
candidate IDs and physical XYZ edge distances. No training, sampling, model
parameter or metric-policy changes are made. Real execution is an explicit CLI
operation; importing this module runs no model or data pipeline.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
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
REPO=Path(__file__).resolve().parents[4]
CANDIDATES=64
SIGMAS=(0.,.10)
LAYERS=("layer1","layer2","layer3")
SCOPE="SUPPLEMENTARY_FIXED_VALIDATION_BLOCK_LOCALITY: same saved blocks/checkpoints; not full-room metrics, causal proof, or a robustness benchmark"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+"\n")


def verify_input(directory):
    directory=Path(directory).expanduser().resolve()
    names=("run.json","config.json","manifest.json","provenance.json","selected_points.json","summary.json")
    raw={n:(directory/n).read_bytes() for n in names}
    values={n:json.loads(b) for n,b in raw.items()}
    hashes={n:hashlib.sha256(b).hexdigest() for n,b in raw.items()}
    status,config,manifest,provenance,selection,summary=[values[n] for n in names]
    if status.get("status")!="complete":
        raise ValueError(f"Base graph diagnostic is incomplete: {directory}")
    scopes={r.get("scope","") for r in (status,provenance,summary)}
    if len(scopes)!=1 or not next(iter(scopes)).startswith("FIXED_VALIDATION_BLOCK_DIAGNOSTIC"):
        raise ValueError("Base input must be the completed fixed validation-block diagnostic")
    kinds={r.get("kind") for r in (status,config,manifest,provenance,summary)}
    if len(kinds)!=1 or config["kind"] not in ("REAL_SCRATCH","SYNTHETIC_SMOKE"):
        raise ValueError("Mixed/unsupported real-vs-synthetic base provenance")
    for name in ("config","manifest"):
        if provenance[name+"_sha256"]!=hashes[name+".json"]:
            raise ValueError(f"Base {name} SHA mismatch")
    if (config["noise_seed"]!=0 or provenance["noise_seed"]!=0 or config["geometry_k"]!=CANDIDATES or
        config["num_points"]<CANDIDATES or config["clean_graph_replay"]):
        raise ValueError("Require normal graph config, noise_seed0, geometry_k64 and N>=64")
    for key in ("graph_mode","geometry_k","k","num_points","block_size"):
        if provenance[key]!=config[key]:
            raise ValueError(f"Base config/provenance mismatch: {key}")
    if summary["graph_mode"]!=config["graph_mode"] or not set(SIGMAS)<=set(provenance["noise_stds"]):
        raise ValueError("Base graph summary lacks matched clean/primary-noise endpoints")
    if [r["room_id"] for r in selection]!=provenance["rooms"]:
        raise ValueError("Saved selection/provenance room order mismatch")
    if len({r["room_id"] for r in selection})!=len(selection):
        raise ValueError("Duplicate rooms in saved graph diagnostic selection")
    for room in selection:
        if room["room_id"] not in manifest["val"] or room["room_id"].startswith("Area_5/"):
            raise ValueError("Saved blocks must be validation only, never Area_5")
        if room["selected_blocks"]!=len(room["blocks"]):
            raise ValueError("Saved block count mismatch")
        seen,ordinals=set(),set()
        for block in room["blocks"]:
            ids,ordinal=block["raw_point_indices"],block["evaluation_block_ordinal"]
            if (len(ids)!=config["num_points"] or len(ids)!=len(set(ids)) or seen.intersection(ids) or
                any(type(i)is not int or i<0 for i in ids) or type(ordinal)is not int or ordinal<0 or ordinal in ordinals):
                raise ValueError("Saved raw point IDs must form full, unique, nonpadded blocks")
            seen.update(ids);ordinals.add(ordinal)
    total_blocks=sum(r["selected_blocks"] for r in selection)
    if total_blocks<=0 or total_blocks!=status["selected_blocks"]:
        raise ValueError("No saved blocks or base run block count mismatch")
    for sigma in SIGMAS:
        for layer in LAYERS:
            references=[r for r in summary["rows"] if r["noise_std"]==sigma and r["layer"]==layer]
            if len(references)!=1 or references[0]["blocks"]!=total_blocks or references[0]["sample_points"]!=total_blocks*config["num_points"]:
                raise ValueError("Base clean/primary graph rows disagree with saved selection counts")
    current_sources={}
    for relative,expected in provenance["source_sha256"].items():
        relative=Path(relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Invalid frozen source snapshot path")
        if sha256(directory/"source_snapshot"/relative)!=expected or sha256(REPO/relative)!=expected:
            raise ValueError(f"Base snapshot or current frozen model/data source changed: {relative}")
        current_sources[str(relative)]=expected
    required={"src/models/dgcnn.py","src/models/graph_variants.py","src/baseline/data.py","src/baseline/common.py","src/data/s3dis.py","scripts/diagnose_graph_robustness.py"}
    if not required<=current_sources.keys():
        raise ValueError("Missing required frozen model/data/base-diagnostic source hashes")
    checkpoint=Path(provenance["checkpoint"]).expanduser().resolve()
    if sha256(checkpoint)!=provenance["checkpoint_sha256"]:
        raise ValueError("Base checkpoint SHA mismatch")
    if str(torch.__version__)!=provenance["torch"] or np.__version__!=provenance["numpy"]:
        raise ValueError("Use the same frozen Torch/NumPy environment as base diagnostics")
    return dict(directory=str(directory),config=config,manifest=manifest,provenance=provenance,
                selection=selection,base_summary=summary,checkpoint=checkpoint,input_sha256=hashes,
                selection_fingerprint=digest(selection),current_source_sha256=current_sources)


def frozen_helpers():
    sys.path.insert(0,str(REPO/"src"))
    spec=importlib.util.spec_from_file_location("frozen_base_graph_diagnostics",REPO/"scripts/diagnose_graph_robustness.py")
    base=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    from baseline.data import CachedRooms,evaluation_blocks,rgb_noise_for_room,cache_room,manifest_path
    from baseline.common import read_config,nas_path
    from models.dgcnn import knn,to_model_input
    from models.graph_variants import DGCNNSegWithGraphPolicy
    return dict(base=base,CachedRooms=CachedRooms,evaluation_blocks=evaluation_blocks,rgb_noise_for_room=rgb_noise_for_room,
                cache_room=cache_room,manifest_path=manifest_path,read_config=read_config,nas_path=nas_path,
                knn=knn,to_model_input=to_model_input,model=DGCNNSegWithGraphPolicy)


def prepare_blocks(record,helpers,verified_caches):
    config=helpers["read_config"](Path(record["directory"])/"config.json")
    if sha256(helpers["manifest_path"](config))!=record["provenance"]["manifest_sha256"]:
        raise ValueError("Current NAS split manifest differs from saved base diagnostic")
    cache_root=helpers["nas_path"](config["cache_root"])
    data_root=helpers["nas_path"](config["data_root"])
    if helpers["base"].select_validation_rooms(record["manifest"],record["provenance"]["rooms_per_area"])!=record["provenance"]["rooms"]:
        raise ValueError("Saved room selection differs from the frozen base selection policy")
    cache=helpers["CachedRooms"](cache_root)
    output=[]
    for selected in record["selection"]:
        room_id=selected["room_id"]
        metadata_file=cache_root/"rooms"/room_id/"metadata.json"
        embedded=record["provenance"]["room_metadata"][room_id]
        expected=embedded["metadata_sha256"]
        cache_key=(str(data_root),str(cache_root),room_id)
        if cache_key not in verified_caches:
            if not metadata_file.is_file():
                raise FileNotFoundError(f"Existing NAS cache required: {metadata_file}")
            helpers["cache_room"](data_root,cache_root,room_id)  # verifies existing cache/source; never creates missing cache
            verified_caches[cache_key]=sha256(metadata_file)
        if verified_caches[cache_key]!=expected or sha256(metadata_file)!=expected or json.loads(metadata_file.read_bytes())!=embedded["metadata"]:
            raise ValueError("Current NAS cache metadata differs from saved base provenance")
        room=cache.get(room_id)
        unit=helpers["rgb_noise_for_room"](room_id,len(room),config["noise_seed"])
        expected_blocks=[]
        for ordinal,(features,labels,ids,mask) in enumerate(helpers["evaluation_blocks"](room,config["num_points"],config["block_size"])):
            if not mask.all() or len(np.unique(ids))!=config["num_points"]:
                continue
            expected_blocks.append((ordinal,features,labels,ids,mask))
            if len(expected_blocks)==record["provenance"]["blocks_per_room"]:
                break
        if len(expected_blocks)!=len(selected["blocks"]):
            raise ValueError("Saved block count differs from the frozen generator's first full blocks")
        for saved,(ordinal,features,labels,ids,mask) in zip(selected["blocks"],expected_blocks):
            if (ordinal!=saved["evaluation_block_ordinal"] or not np.array_equal(ids,np.asarray(saved["raw_point_indices"])) or
                not np.array_equal(mask,np.ones(config["num_points"],dtype=bool))):
                raise ValueError("Exact saved raw point IDs, order or nonpadding masks changed")
            output.append(dict(room_id=room_id,ordinal=ordinal,features=features.copy(),labels=np.array(labels,copy=True),
                               unit_noise=unit[ids].copy(),raw_ids_sha256=digest(ids.tolist())))
    return config,output


@torch.no_grad()
def spatial_edge_arrays(xyz,idx,candidates,labels,atol_m=1e-6,rtol=1e-5):
    """Nonself edges; float64 physical distances over fixed float32 input XYZ.

    Radius is max distance to the same exact 64 candidate IDs, not a fresh
    double-precision nearest-neighbor query. ID exclusion can be positive at
    tied XYZ distances even when no edge exceeds this physical radius.
    """
    if xyz.ndim!=3 or xyz.size(1)!=3 or idx.shape[:2]!=(xyz.size(0),xyz.size(2)) or candidates.shape[:2]!=idx.shape[:2]:
        raise ValueError("Require XYZ (B,3,N), graph (B,N,k), candidates (B,N,M)")
    coordinates=xyz.double().transpose(1,2)
    batch=torch.arange(xyz.size(0),device=xyz.device)[:,None,None]
    query=torch.arange(xyz.size(2),device=xyz.device)[None,:,None]
    distances=torch.linalg.vector_norm(coordinates[batch,idx]-coordinates.unsqueeze(2),dim=-1)
    candidate_distances=torch.linalg.vector_norm(coordinates[batch,candidates]-coordinates.unsqueeze(2),dim=-1)
    radius=candidate_distances.max(-1)[0]
    valid=idx!=query
    member=(idx.unsqueeze(-1)==candidates.unsqueeze(-2)).any(-1)
    beyond=distances>radius.unsqueeze(-1)+atol_m+rtol*radius.unsqueeze(-1)
    neighbor_labels=labels[batch,idx]
    return {"edge_count":int(valid.sum()),"outside_candidate_count":int((valid & ~member).sum()),
            "beyond_radius_count":int((valid & beyond).sum()),
            "same_label_edges":int((valid & (neighbor_labels==labels.unsqueeze(-1))).sum()),
            "distances_m":distances[valid].cpu().numpy()}


def pool_summary(parts):
    distances=np.concatenate([p["distances_m"] for p in parts])
    edges=sum(p["edge_count"] for p in parts)
    if edges<=0 or len(distances)!=edges or not np.isfinite(distances).all():
        raise ValueError("No finite nonself edges for pooled locality summary")
    outside=sum(p["outside_candidate_count"] for p in parts)
    beyond=sum(p["beyond_radius_count"] for p in parts)
    same=sum(p["same_label_edges"] for p in parts)
    quantiles=np.quantile(distances,[.5,.9,.95],method="linear")
    return dict(nonself_edges=edges,outside_candidate_edges=outside,outside_candidate_fraction=outside/edges,
                beyond_radius_edges=beyond,beyond_radius_fraction=beyond/edges,same_label_edges=same,
                semantic_edge_purity=same/edges,mean_xyz_distance_m=float(distances.mean()),
                p50_xyz_distance_m=float(quantiles[0]),p90_xyz_distance_m=float(quantiles[1]),p95_xyz_distance_m=float(quantiles[2]))


def run(diagnostics,device,output,atol_m=1e-6,rtol=1e-5):
    output=Path(output).expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Fresh output directory required: {output}")
    if not math.isfinite(atol_m) or not math.isfinite(rtol) or atol_m<0 or rtol<0:
        raise ValueError("Distance tolerances must be finite and nonnegative")
    records=[verify_input(p) for p in diagnostics]
    if not records:
        raise ValueError("At least one completed base diagnostic is required")
    if len({r["config"]["kind"] for r in records})!=1:
        raise ValueError("Never mix real and synthetic locality inputs")
    keys=[(r["config"]["graph_mode"],r["config"]["seed"],r["config"]["label_fraction"]) for r in records]
    if len(keys)!=len(set(keys)):
        raise ValueError("Duplicate policy/seed/budget locality inputs")
    if len({r["selection_fingerprint"] for r in records})!=1 or len({digest(r["manifest"]) for r in records})!=1:
        raise ValueError("Locality cohort must share the same saved raw point IDs/blocks and validation manifest")
    helpers=frozen_helpers()
    target=torch.device(device)
    output.mkdir(parents=True,exist_ok=False)
    kind=records[0]["config"]["kind"]
    write_json(output/"run.json",dict(status="running",kind=kind,scope=SCOPE))
    try:
        provenance={"scope":SCOPE,"kind":kind,"created_at_utc":datetime.now(timezone.utc).isoformat(),
                    "script_sha256":sha256(__file__),"device":str(target),"torch":str(torch.__version__),
                    "numpy":np.__version__,"cuda_runtime":torch.version.cuda,"candidate_k":CANDIDATES,
                    "sigmas":list(SIGMAS),"noise_seed":0,"distance_atol_m":atol_m,"distance_rtol":rtol,
                    "candidate_definition":"Exact IDs returned by frozen fp32 knn(input XYZ,64), including self according to original tie behavior.",
                    "radius_definition":"r64(i)=max float64 Euclidean XYZ distance from query i to those same 64 candidate IDs.",
                    "radius_exceedance":"distance > r64 + distance_atol_m + distance_rtol*r64",
                    "percentiles":"Pooled nonself edges across the exact saved full blocks; numpy.quantile(method=linear).",
                    "tie_note":"Separately computed k20 and k64 XYZ ID sets need not be nested under ties. Positive ID exclusion for first/static graphs does not imply a spatially longer edge. No zero-membership assertion is applied to those graphs.",
                    "interpretation":"Descriptive evidence of whether a restriction is active at these checkpoints/blocks; not causal proof, new training, full-room metrics, or a robustness benchmark.",
                    "inputs":[]}
        shutil.copyfile(__file__,output/"analysis_source.py")
        prepared,verified_caches={},{}
        rows=[]
        for record in records:
            raw_config=record["config"]
            cache_key=(str(Path(raw_config["data_root"]).resolve()),str(Path(raw_config["cache_root"]).resolve()),
                       raw_config["num_points"],raw_config["block_size"],record["selection_fingerprint"])
            if cache_key not in prepared:
                normalized,blocks=prepare_blocks(record,helpers,verified_caches)
                prepared[cache_key]=(normalized,blocks)
            config=dict(prepared[cache_key][0]); config.update(raw_config)
            for key in ("data_root","cache_root"):
                config[key]=str(helpers["nas_path"](config[key]))
            blocks=prepared[cache_key][1]
            # All input records independently prove their metadata against the already-verified NAS cache.
            for room_id,embedded in record["provenance"]["room_metadata"].items():
                metadata_file=helpers["nas_path"](config["cache_root"])/"rooms"/room_id/"metadata.json"
                if sha256(metadata_file)!=embedded["metadata_sha256"] or json.loads(metadata_file.read_bytes())!=embedded["metadata"]:
                    raise ValueError("Shared fixed blocks have changed cache provenance")
            saved=torch.load(record["checkpoint"],map_location="cpu",weights_only=True)
            helpers["base"]._validate_checkpoint(saved,config,record["manifest"],record["provenance"]["manifest_sha256"])
            if saved["epoch"]!=record["provenance"]["checkpoint_epoch"]:
                raise ValueError("Base checkpoint epoch differs from saved checkpoint provenance")
            model=helpers["model"](k=config["k"],emb_dims=config["emb_dims"],dropout=config["dropout"],
                                     graph_mode=config["graph_mode"],geometry_k=config["geometry_k"])
            model.load_state_dict(saved["model"],strict=True);model.to(target).eval()
            parts={(sigma,layer):[] for sigma in SIGMAS for layer in LAYERS}
            with torch.inference_mode():
                for block in blocks:
                    clean=helpers["to_model_input"](block["features"]).to(target)
                    labels=torch.as_tensor(block["labels"],dtype=torch.long,device=target)[None]
                    candidates=helpers["knn"](clean[:,:3],CANDIDATES)
                    _,clean_graphs=model.forward_with_graphs(clean)
                    for sigma in SIGMAS:
                        if sigma==0:
                            graphs=clean_graphs
                        else:
                            features=block["features"].copy()
                            features[:,3:]=np.clip(features[:,3:]+sigma*block["unit_noise"],0.,1.)
                            _,graphs=model.forward_with_graphs(helpers["to_model_input"](features).to(target))
                        invariant=LAYERS if config["graph_mode"]=="static_xyz" else ("layer1",)
                        if any(not torch.equal(graphs[layer],clean_graphs[layer]) for layer in invariant):
                            raise AssertionError("RGB-only corruption changed an XYZ-fixed graph")
                        for layer in LAYERS:
                            values=spatial_edge_arrays(clean[:,:3],graphs[layer],candidates,labels,atol_m,rtol)
                            if config["graph_mode"]=="geometry_limited" and layer in ("layer2","layer3") and values["outside_candidate_count"]:
                                raise AssertionError("Geometry-limited feature graph escaped exact XYZ candidate IDs")
                            parts[sigma,layer].append(values)
            for (sigma,layer),values in parts.items():
                pooled=pool_summary(values)
                base_rows=[r for r in record["base_summary"]["rows"] if r["noise_std"]==sigma and r["layer"]==layer]
                if len(base_rows)!=1:
                    raise ValueError("Missing/duplicate base semantic graph reference")
                reference=base_rows[0]
                condition="clean" if sigma==0 else "noisy"
                matches=(pooled["nonself_edges"]==reference[condition+"_edges"] and pooled["same_label_edges"]==reference[condition+"_same"])
                rows.append(dict(kind=kind,graph_mode=config["graph_mode"],seed=config["seed"],label_fraction=config["label_fraction"],
                                 noise_std=sigma,noise_seed=0,layer=layer,blocks=len(blocks),sample_points=len(blocks)*config["num_points"],
                                 checkpoint_sha256=record["provenance"]["checkpoint_sha256"],selection_fingerprint=record["selection_fingerprint"],
                                 base_semantic_edge_counts_match=matches,**pooled))
            provenance["inputs"].append({"directory":record["directory"],"input_sha256":record["input_sha256"],
                "checkpoint_sha256":record["provenance"]["checkpoint_sha256"],"checkpoint_epoch":saved["epoch"],
                "selection_fingerprint":record["selection_fingerprint"],"source_sha256":record["current_source_sha256"],
                "room_metadata_sha256":{room:v["metadata_sha256"] for room,v in record["provenance"]["room_metadata"].items()},
                "block_identities":[dict(room_id=b["room_id"],ordinal=b["ordinal"],raw_ids_sha256=b["raw_ids_sha256"]) for b in blocks]})
            print(f"locality complete {config['graph_mode']} seed={config['seed']} labels={config['label_fraction']}",flush=True)
            del model,saved,parts
        write_json(output/"provenance.json",provenance)
        write_json(output/"summary.json",dict(scope=SCOPE,kind=kind,rows=rows))
        with (output/"summary.csv").open("w",newline="") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
        lines=["# Supplementary fixed validation-block locality", "", SCOPE,"",
               "Same saved full, nonpadded blocks and checkpoint weights; clean and primary RGB sigma=0.10. Labels are used only for descriptive edge purity.",
               "Distances are meters in the sampled input block. All statistics pool nonself edges; no sampling or parameter changes.",
               provenance["radius_definition"],provenance["radius_exceedance"],provenance["tie_note"],"",
               "| Labels | Seed | Policy | Sigma | Layer | Edges | Outside candidate IDs | Beyond radius | Mean m | p50 m | p90 m | p95 m | Edge purity |",
               "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['label_fraction']:.0%} | {r['seed']} | {r['graph_mode']} | {r['noise_std']:.2f} | {r['layer']} | {r['nonself_edges']} | {100*r['outside_candidate_fraction']:.4f}% | {100*r['beyond_radius_fraction']:.4f}% | {r['mean_xyz_distance_m']:.6f} | {r['p50_xyz_distance_m']:.6f} | {r['p90_xyz_distance_m']:.6f} | {r['p95_xyz_distance_m']:.6f} | {r['semantic_edge_purity']:.6f} |")
        if any(not r["base_semantic_edge_counts_match"] for r in rows):
            lines += ["","Recomputed semantic edge counts differ from base records in some conditions; inspect the explicit per-row flags and device/software provenance before combining evidence."]
        lines += ["",provenance["interpretation"]]
        if kind=="SYNTHETIC_SMOKE":
            lines.insert(0,"SYNTHETIC SMOKE — NOT REAL EXPERIMENT RESULTS")
        (output/"REPORT.md").write_text("\n".join(lines)+"\n")
        write_json(output/"run.json",dict(status="complete",scope=SCOPE,kind=kind,inputs=len(records),rows=len(rows)))
        return output
    except Exception as exc:
        write_json(output/"run.json",dict(status="failed",scope=SCOPE,kind=kind,error=str(exc)))
        raise


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--diagnostics",type=Path,nargs="+",required=True)
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--output",type=Path,required=True,help="Fresh directory")
    parser.add_argument("--distance-atol-m",type=float,default=1e-6)
    parser.add_argument("--distance-rtol",type=float,default=1e-5)
    args=parser.parse_args(argv)
    try:
        result=run(args.diagnostics,args.device,args.output,args.distance_atol_m,args.distance_rtol)
    except (ValueError,KeyError,OSError,AssertionError) as exc:
        parser.error(str(exc))
    print(result)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
