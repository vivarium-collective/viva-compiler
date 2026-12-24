"""Two real Viva providers, synthetic mechanistic discrimination, auditable evidence."""
from pathlib import Path
import json, hashlib, math, os
import numpy as np
from discovery_engine.phases.model_architect import ModelBuildRequest,choose_acquisition_route,model_version
from discovery_engine.phases.experiment_search import ExperimentSearchSpace,design_by_invention
from discovery_engine.phases.experiment_design import commit_decision_rule,register_prediction
from discovery_engine.phases.evaluation import evaluate_claim_support
from viva_emitters.parquet_emitter import ParquetEmitter
from viva_emitters import RunReader
from checked_sbml import make_core

OUT=Path(os.environ.get("PROVIDER_EVIDENCE_DIR",str(Path(__file__).parent/"evidence"))).resolve()
STUDY="discriminate-reverse-reaction"
HYP=[{"id":"reversible","study":STUDY,"statement":"A reversibly interconverts with B."},
     {"id":"irreversible","study":STUDY,"statement":"A converts to B without reverse flux."}]
def dump(path,v):Path(path).write_text(json.dumps(v,indent=2,allow_nan=False))
def investigate():
    cases=[r for backend in ("tellurium","copasi") for r in json.loads((OUT/backend/"batch.json").read_text())]
    pairs={}
    for m in ("reversible","irreversible"):
        for t in (2.,4.,8.):
            r=[q for q in cases if q["mechanism"]==m and q["duration"]==t]
            assert len(r)==2 and r[0]["package_pin"]["sbml_sha256"]==r[1]["package_pin"]["sbml_sha256"]
            err=max(float(np.max(np.abs(np.asarray(r[0]["trajectory"][k])-r[1]["trajectory"][k]))) for k in ("time","A","B"))
            assert err<1e-6
            pairs[(m,t)]={"value":float(np.mean([q["end_fraction"] for q in r])),"uncertainty":.025,"solver_max_difference":err}
    request=ModelBuildRequest(question_id="q-reversibility",required_mechanisms=["mass_action_reaction","uniform_time_course"],required_observables=["A","B"],candidate_formalisms=["SBML deterministic reaction network"],validation=["analytic trajectory","mass conservation","independent simulator parity"])
    catalog=[{"id":pkg,"composite":"checked-sbml-utc","capability":["mass_action_reaction","uniform_time_course"],"package":pkg,"fidelity":"deterministic ODE"} for pkg in ("viva-tellurium","viva-copasi")]
    routes=choose_acquisition_route(request,catalog)
    # ModelVersions identify science; provider-specific realization IDs identify execution.
    models={m:model_version("checked-sbml-utc",{"mechanism":m,"kf":.5,"kr":.3 if m=="reversible" else 0.},origin={"kind":"authored"}) for m in ("reversible","irreversible")}
    dump(OUT/"model-operation.json",{"request":request,"routes":routes,"models":models,
        "realizations":[{"model_version":models[x["mechanism"]]["id"],"backend":x["backend"],"duration":x["duration"],"realization_id":x["realization_id"],"package_pin":x["package_pin"]} for x in cases]})
    space=ExperimentSearchSpace(interventions=[{"parameter":"duration","values":[2.,4.,8.]}],
        observables=["end_fraction"],controls=[{"name":"irreversible","role":"matched_baseline"}],model_versions=list(models.values()),replicates=3)
    def predict(h,regime):return {k:pairs[(h["id"],regime["duration"])][k] for k in ("value","uncertainty")}
    arms=[{"name":"reversible","role":"treatment"},{"name":"irreversible","role":"matched_baseline"}]
    design=design_by_invention({"hypotheses":HYP},STUDY,space,predict=predict,arms=arms,min_score=.01)
    assert design["design"] is not None,design
    d=design["design"]; selected=d["invented_regime"]; t=selected["duration"]
    predicted=[]
    for h in HYP:
        value=predict(h,selected)["value"]
        predicted.append({**h,"predictions":[{"observable":"end_fraction","when":selected,"expected":{"low":max(0,value-.05),"high":min(1,value+.05)}}]})
    committed=commit_decision_rule(predicted,"end_fraction")
    predictions=[{**p,"model_version":models[h["id"]]["id"]} for h in predicted for p in register_prediction(h,"end_fraction")]
    dump(OUT/"experiment-operation.json",{"search":space.to_dict(),"design":d,"predictions":predictions,"decision":committed})
    # Independent synthetic measurement fixture, not empirical data. Commit before reading/generating.
    rng=np.random.default_rng(20261224)
    y=(.5/.8)*(1-math.exp(-.8*t))
    observed=np.clip(y+rng.normal(0,.01,3),0,1)
    mean=float(observed.mean())
    comparison={p["hypothesis_id"]:p["expected"]["low"]<=mean<=p["expected"]["high"] for p in predictions}
    verdict={h:evaluate_claim_support({"net":1 if ok else -1},"provisional",has_quantitative=True) for h,ok in comparison.items()}
    # Real emitter/readback for the selected mechanistic trajectory; no native emitter claim.
    selected_run=next(q for q in cases if q["backend"]=="tellurium" and q["mechanism"]=="reversible" and q["duration"]==t)
    dest=OUT/"parquet"; c=make_core()
    em=ParquetEmitter({"out_dir":str(dest),"threaded":False,"batch_size":32,
      "partitioning_keys":["experiment_id","variant","lineage_seed","generation","agent_id"],
      "metadata":{"experiment_id":"sbml-substitution","variant":0,"lineage_seed":0,"generation":1,"agent_id":"reactor","realization_id":selected_run["realization_id"]}},c)
    try:
        for i,tm in enumerate(selected_run["trajectory"]["time"]):
            em.update({"global_time":tm,"B":selected_run["trajectory"]["B"][i],"A":selected_run["trajectory"]["A"][i]})
        em.close(success=True)
    except Exception:em.close(success=False);raise
    rr=RunReader.open(str(dest/"sbml-substitution")); frame=rr.series("B")
    val=frame["value" if "value" in frame.columns else "B"].to_numpy()
    assert len(val)==21 and abs(float(val[-1])-selected_run["end_fraction"])<1e-12
    summary={"question":"Does reverse flux explain incomplete conversion?","model_versions":models,"runs":len(cases),
      "max_solver_difference":max(q["solver_max_difference"] for q in pairs.values()),
      "max_analytic_error":max(q["analytic_max_error"] for q in cases),"max_mass_error":max(q["mass_error"] for q in cases),
      "regime":selected,"design_score":d["score"],"predictions":predictions,"synthetic_observations":observed.tolist(),"observation_mean":mean,
      "verdict":verdict,"evidence_status":"synthetic validation only; no empirical data",
      "emitter_readback":{"rows":len(val),"final_B":float(val[-1]),"realization_id":selected_run["realization_id"]},
      "synthesis":{"supported_scope":"The two providers agree with independent analytic trajectories and the synthetic fixture distinguishes the two mechanisms.","unresolved":"Acquire real time-course data with measurement uncertainty; test parameter identifiability and compare candidate mechanisms; no empirical closure."},
      "cases":cases}
    dump(OUT/"summary.json",summary)
    return summary
if __name__=="__main__":print(json.dumps({k:v for k,v in investigate().items() if k!="cases"},indent=2))
