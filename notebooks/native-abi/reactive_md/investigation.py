"""Use the real Discovery Engine Model/Experiment APIs on native MD evidence.

A training experiment selects a regime; held-out synthetic runs exercise the
precommitted rule. No claim about real chemistry is made.
"""
from dataclasses import asdict,replace
from pathlib import Path
import json, numpy as np
from discovery_engine.phases.model_architect import ModelBuildRequest,model_version,choose_acquisition_route
from discovery_engine.phases.experiment_search import ExperimentSearchSpace,design_by_invention
from discovery_engine.phases.experiment_design import commit_decision_rule,register_prediction
from viva_emitters.parquet_emitter import ParquetEmitter
from viva_emitters import RunReader
from .model import Parameters,make_core, SPEC_PATH
from .native_execution import run_native

STUDY="reactive-binding"
HYP=[{"id":"reversible","study":STUDY,"statement":"Contact association competes with stretch-triggered dissociation."},
     {"id":"irreversible","study":STUDY,"statement":"Contact association occurs but formed bonds are retained."}]
def dump(path,value):Path(path).write_text(json.dumps(value,indent=2,allow_nan=False))
def metric(rows):return float(np.mean([r["bound_fraction"] for r in rows[-5:]]))

def emit_and_read(result,directory,p):
    directory=Path(directory)
    emitter=ParquetEmitter({"out_dir":str(directory),"threaded":False,"batch_size":40,
       "partitioning_keys":["experiment_id","variant","lineage_seed","generation","agent_id"],
       "metadata":{"experiment_id":"reactive-binding","variant":0,"lineage_seed":p.seed,"generation":1,"agent_id":"ensemble","realization_id":result["realization_id"]}},make_core(p))
    try:
        for row in result["rows"]:emitter.update({"global_time":row["time"],**{k:v for k,v in row.items() if k!="time"}})
        emitter.close(success=True)
    except Exception:
        emitter.close(success=False);raise
    reader=RunReader.open(str(directory/"reactive-binding"))
    frame=reader.series("bound_fraction")
    # Look up the value column by reader's canonical observable name.
    col="value" if "value" in frame.columns else "bound_fraction"
    values=frame[col].to_numpy()
    assert len(values)==len(result["rows"])
    return float(np.mean(values[-5:])),frame.columns

def investigate(out="evidence/investigation"):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    base=Parameters(side=4,block=100)
    request=ModelBuildRequest(question_id="q-binding-reversibility",
       required_mechanisms=["molecular_dynamics","topology_reaction"],
       required_observables=["bound_fraction","formed","broken","atoms"],
       candidate_formalisms=["classical MD","stochastic topology transformation"],
       validation=["atom conservation","bond event ledger","native/Python parity","held-out seeds"])
    # Catalog reflects the existing provider and the checked local model; native
    # release is not inferred from registry text.
    catalog=[{"id":"viva-lammps","composite":"pbg_lammps.composites.lj-box-model",
              "capability":["molecular_dynamics"],"fidelity":"coarse-grained MD","source":"ecosystem","package":"viva-lammps"},
             {"id":"reactive-md-local","composite":"reactive_md.reactive_molecules",
              "capability":["molecular_dynamics","topology_reaction"],"fidelity":"coarse-grained MD"}]
    routes=choose_acquisition_route(request,catalog)
    versions={h["id"]:model_version("reactive_md.reactive_molecules",{"mechanism":h["id"],"side":base.side,
        "model_source":"checked-template-bond-react","spec_sha256":__import__("hashlib").sha256(SPEC_PATH.read_bytes()).hexdigest()},
        origin={"kind":"authored"}) for h in HYP}
    dump(out/"model-operation.json",{"request":request,"routes":routes,"model_versions":versions})
    # Forward simulation predictor; training seeds independent of held-out seeds.
    cache={};training=[]
    def predict(h,regime):
        temperature=regime["temperature"];key=(h["id"],temperature)
        if key not in cache:
            y=[]
            for seed in (101,102,103):
                p=replace(base,temperature=temperature,mechanism=h["id"],seed=seed)
                result=run_native(p,out/"train"/f"{h['id']}-{temperature}-{seed}",20)
                value=metric(result["rows"]);y.append(value)
                training.append({"mechanism":h["id"],"temperature":temperature,"seed":seed,"metric":value,"realization_id":result["realization_id"]})
            cache[key]={"value":float(np.mean(y)),"uncertainty":max(float(np.std(y,ddof=1)),.025)}
        return cache[key]
    arms=[{"name":"reversible","role":"treatment"},{"name":"irreversible","role":"matched_baseline"},
          {"name":"reaction-disabled","role":"negative_control"}]
    space=ExperimentSearchSpace(interventions=[{"parameter":"temperature","values":[0.4,0.8,1.4]}],
           observables=["bound_fraction"],controls=arms[1:],model_versions=list(versions.values()),replicates=3)
    designed=design_by_invention({"hypotheses":HYP},STUDY,space,predict=predict,arms=arms,min_score=0.01)
    dump(out/"training-predictions.json",training)
    design=designed["design"]
    if design is None:
        dump(out/"experiment-operation.json",designed);return {"status":"abstained","design":designed}
    print("INVENTED",design["invented_regime"],"score",design["score"],flush=True)
    regime=design["invented_regime"]
    # Construct precommitted bands and rule before any held-out run.
    hypotheses=[]
    for h in HYP:
        pred=predict(h,regime);mid=pred["value"];w=max(2*pred["uncertainty"],.05)
        hypotheses.append({**h,"predictions":[{"observable":"bound_fraction","when":regime,
                            "expected":{"low":max(0,mid-w),"high":min(1,mid+w)}}]})
    decision=commit_decision_rule(hypotheses,"bound_fraction")
    registered=[]
    for h in hypotheses:
        for pred in register_prediction(h,"bound_fraction"):
            registered.append({**pred,"model_version":versions[h["id"]]["id"]})
    committed={"search_space":space.to_dict(),"design":design,"predictions":registered,
               "decision_criterion":decision,"control_roles":arms,
               "heldout_seeds":[401,402,403],"observable_definition":"mean bound_fraction of final five macro barriers"}
    dump(out/"experiment-operation.json",committed)
    held=[]
    for mech in ("reversible","irreversible","disabled"):
        for seed in committed["heldout_seeds"]:
            p=replace(base,temperature=regime["temperature"],mechanism=mech,seed=seed)
            result=run_native(p,out/"heldout"/f"{mech}-{seed}",20)
            value=metric(result["rows"])
            if seed==401 and mech=="reversible":
                readback,cols=emit_and_read(result,out/"emitter-store",p)
                assert abs(readback-value)<1e-12
                dump(out/"emitter-evidence.json",{"reader_columns":cols,"metric":readback,"realization_id":result["realization_id"]})
            held.append({"mechanism":mech,"seed":seed,"metric":value,"realization_id":result["realization_id"],
                         "rows":result["rows"]})
    # A synthetic oracle from the reversible model; no real experimental observations.
    y=float(np.mean([q["metric"] for q in held if q["mechanism"]=="reversible"]))
    supported=[]
    for pred in registered:
        band=pred["expected"]
        if band["low"]<=y<=band["high"]:supported.append(pred["hypothesis_id"])
    verdict="supports "+supported[0] if len(supported)==1 else "underdetermined" if supported else "anomaly"
    summary={"status":"synthetic validation only","regime":regime,"verdict":verdict,"synthetic_oracle_mean":y,
      "registered_predictions":registered,"arms":[{"mechanism":m,"mean":float(np.mean([r["metric"] for r in held if r["mechanism"]==m]))} for m in ("reversible","irreversible","disabled")],
      "heldout":held}
    dump(out/"result.json",summary)
    return summary

if __name__=="__main__":print(json.dumps({k:v for k,v in investigate().items() if k!="heldout"},indent=2))
