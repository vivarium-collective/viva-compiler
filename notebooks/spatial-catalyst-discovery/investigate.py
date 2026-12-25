"""Two evidence-driven cycles. Actual DE design API calls executable model callback."""
from pathlib import Path
from dataclasses import asdict,replace
import json,os,hashlib
import numpy as np
from model import Parameters,run,make_core,G,N
from discovery_engine.phases.hypothesis_proposal import build_hypothesis_proposal,promote_to_hypothesis
from discovery_engine.phases.model_architect import ModelBuildRequest,choose_acquisition_route,model_version
from discovery_engine.phases.experiment_search import ExperimentSearchSpace,design_by_invention
from discovery_engine.phases.experiment_design import commit_decision_rule,register_prediction
from discovery_engine.phases.evaluation import evaluate_claim_support
from discovery_engine.phases.scientific_explanation import build_scientific_explanation,validate_explanation,evidence_fingerprint
from viva_emitters.parquet_emitter import ParquetEmitter
from viva_emitters import RunReader

OUT=Path(os.environ.get("SPATIAL_EVIDENCE","evidence/investigation"))
OUT.mkdir(parents=True,exist_ok=True)
def dump(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False))
def metric(r):return r["frames"][-1]["conversion"]
def compact(r,label,phase,case,cycle):
    return {"id":f"{cycle}/{phase}/{case}","cycle":cycle,"phase":phase,"hypothesis":label,
      "parameters":r["parameters"],"backend":r["backend"],"realization_id":r["realization_id"],
      "seconds":r["seconds"],"conversion":metric(r),"max_mass_error":max(f["mass_error"] for f in r["frames"]),
      "conversion_trace":[f["conversion"] for f in r["frames"]]}
ALL=[];RECEIPTS={};REALIZATIONS={}
def execute(p,backend,label,phase,case,cycle,blocks):
    path=OUT/"runs"/cycle/phase/case
    r=run(p,blocks=blocks,out=path,backend=backend)
    row=compact(r,label,phase,case,cycle);ALL.append(row)
    RECEIPTS[row["id"]]=json.loads((path/"build-receipt.json").read_text())
    REALIZATIONS[row["id"]]=json.loads((path/"realization.json").read_text())
    print(cycle,phase,case,round(row["conversion"],5),flush=True)
    return r

def persist_trace(r,cycle):
    core=make_core()
    root=OUT/"parquet"
    em=ParquetEmitter({"out_dir":str(root),"threaded":False,"batch_size":32,
      "partitioning_keys":["experiment_id","variant","lineage_seed","generation","agent_id"],
      "metadata":{"experiment_id":cycle,"variant":0,"lineage_seed":r["parameters"]["seed"],"generation":1,"agent_id":"world","realization_id":r["realization_id"]}},core)
    try:
        for f in r["frames"]:
            em.update({"global_time":f["time"],"conversion":f["conversion"],"mass_error":f["mass_error"]})
        em.close(success=True)
    except Exception:em.close(success=False);raise
    frame=RunReader.open(str(root/cycle)).series("conversion")
    vals=frame["value" if "value" in frame.columns else "conversion"].to_numpy()
    assert len(vals)==len(r["frames"]) and abs(float(vals[-1])-metric(r))<1e-12
    return {"rows":len(vals),"last_conversion":float(vals[-1]),"realization_id":r["realization_id"]}

def cycle(cid,question,base,axis,values,parents=(),blocks=8):
    out=OUT/cid;out.mkdir(exist_ok=True)
    dump(out/"question.json",question)
    # Explicit hypotheses authored from the causal alternatives, validated by DE.
    labels={};hyps=[];proposals=[]
    for label,gain,statement,mech in [
       ("feedback",4.,"Substrate-directed catalyst motion accelerates conversion.","A gradient steers catalyst trajectories; occupancy controls rate."),
       ("passive",0.,"Thermal motion alone explains conversion.","Catalyst motion is independent of substrate; occupancy controls rate.")]:
        prop=build_hypothesis_proposal(statement,mechanism=mech,
          predictions=[{"observable":"conversion","expected":{"low":0.,"high":1.},
             "falsifier":"Held-out conversion outside the registered regime-specific prediction interval."}],
          assumptions=["coarse-grained periodic system","fixed catalyst count","mass-conserving A->B"],
          alternatives=["unmodeled adsorption","different catalyst activity"],provenance={"trigger":question["id"],"by":"authored deterministic policy","source":"coupled model"})
        prop["study"]=cid
        h=promote_to_hypothesis(prop);labels[h["id"]]=(label,gain);proposals.append(prop);hyps.append(h)
    dump(out/"hypotheses.json",{"proposals":proposals,"hypotheses":hyps,"note":"Initial [0,1] is a feasibility bound, not a discriminating prediction; numerical predictions follow simulation."})
    req=ModelBuildRequest(question_id=question["id"],required_mechanisms=["molecular_dynamics","mass_action","diffusion","feedback_coupling"],
        required_observables=["conversion","positions","A","B","occupancy"],candidate_formalisms=["MD","ODE","PDE finite difference"],
        validation=["clock synchronization","mass conservation","negative control","native provider parity","held-out seeds"])
    catalog=[{"id":"viva-lammps","composite":"pbg_lammps.model.LammpsModelProcess","capability":["molecular_dynamics"],"package":"viva-lammps"},
             {"id":"viva-tellurium","composite":"viva_tellurium.TelluriumProcess","capability":["mass_action"],"package":"viva-tellurium"},
             {"id":"spatio-flux","composite":"spatio_flux.processes.diffusion_advection.DiffusionAdvection","capability":["diffusion"],"package":"spatio-flux"},
             {"id":"local-feedback","composite":"model.FieldChemistry","capability":["feedback_coupling"]}]
    routes=choose_acquisition_route(req,catalog)
    # Build requests and routes are emitted before actual simulations. Here the
    # explicit trusted adapter policy resolves them; no dynamic code install.
    versions={h["id"]:model_version("spatial-catalyst",{"feedback":labels[h["id"]][1],
       "diffusion":base.diffusion,"contrast":base.contrast,"grid":G,"particles":N,"intervention":axis,
       "model_source_sha256":hashlib.sha256(Path(__file__).with_name("model.py").read_bytes()).hexdigest()},
       parent_ids=list(parents),origin={"kind":"authored","question":question["id"]}) for h in hyps}
    dump(out/"model-operation.json",{"request":req,"routes":routes,"model_versions":versions,
      "execution_policy":"trusted provider catalog -> checked source -> compiler -> actual Composite; callback below binds each candidate intervention"})
    cache={}
    def predict(h,regime):
        label,gain=labels[h["id"]];v=regime[axis];key=(label,v)
        if key not in cache:
            samples=[]
            for seed in (101,102,103):
                p=replace(base,feedback=gain,seed=seed,**{axis:v})
                r=execute(p,"abi",label,"prediction",f"{label}-{v:g}-{seed}",cid,blocks)
                samples.append(metric(r))
            cache[key]={"value":float(np.mean(samples)),"uncertainty":max(float(np.std(samples,ddof=1)),.007),"samples":samples}
        return {k:cache[key][k] for k in ("value","uncertainty")}
    arms=[{"name":"feedback","role":"treatment"},{"name":"passive","role":"matched_baseline"},{"name":"no-reaction","role":"negative_control"}]
    space=ExperimentSearchSpace(interventions=[{"parameter":axis,"values":values}],observables=["conversion"],controls=arms[1:],model_versions=list(versions.values()),replicates=3)
    design=design_by_invention({"hypotheses":hyps},cid,space,predict=predict,arms=arms,min_score=.025)
    pred_table=[{"hypothesis":k[0],axis:k[1],**v} for k,v in sorted(cache.items())]
    dump(out/"search.json",{"space":space.to_dict(),"prediction_table":pred_table,"result":design})
    if design["design"] is None:return {"id":cid,"question":question,"status":"abstained","search":pred_table,"design":design}
    d=design["design"];reg=d["invented_regime"];chosen=reg[axis]
    registered=[];pred_h=[]
    for h in hyps:
        p=predict(h,reg);delta=max(2*p["uncertainty"],.015)
        h={**h,"predictions":[{"observable":"conversion","when":reg,"expected":{"low":max(0.,p["value"]-delta),"high":min(1.,p["value"]+delta)}}]}
        pred_h.append(h)
        for r in register_prediction(h,"conversion"):
            registered.append({**r,"label":labels[h["id"]][0],"model_version":versions[h["id"]]["id"]})
    decision=commit_decision_rule(pred_h,"conversion")
    plan={"design":d,"decision_rule":decision,"registered_predictions":registered,
      "replicate_seeds":[601,602,603],"synthetic_oracle":"feedback arm on independent held-out seeds using existing viva-lammps package provider",
      "observable":f"product fraction B at {blocks*base.interval:g} reduced time units","prediction_bands":"heuristic +/- max(2 sample SD, .015), not confidence intervals"}
    dump(out/"experiment-operation.json",plan) # before any held-out run
    held={};snapshot={}
    for label,gain in [("feedback",4.),("passive",0.),("no-reaction",4.)]:
        held[label]=[]
        for seed in (601,602,603):
            p=replace(base,feedback=gain,seed=seed,rate=0. if label=="no-reaction" else base.rate,**{axis:chosen})
            r=execute(p,"package",label,"heldout",f"{label}-{seed}",cid,blocks)
            held[label].append(metric(r))
            if seed==601:snapshot[label]=r
    assert max(abs(x) for x in held["no-reaction"])<1e-10
    observed=float(np.mean(held["feedback"]))
    verdict={p["label"]:evaluate_claim_support({"net":1 if p["expected"]["low"]<=observed<=p["expected"]["high"] else -1},"provisional",has_quantitative=True) for p in registered}
    # Same simulation-derived fixture, not empirical observation and not an
    # independent physical truth. Provider parity + seed separation only.
    evaluation={"synthetic_observations":held["feedback"],"synthetic_mean":observed,"heldout_arms":held,
       "verdicts":verdict,"feedback_minus_passive":float(np.mean(held["feedback"])-np.mean(held["passive"])),
       "emitter_readback":persist_trace(snapshot["feedback"],cid),"scope":"synthetic software validation only"}
    dump(out/"evaluate.json",evaluation)
    discriminated=verdict.get("feedback")=="provisionally-supported" and verdict.get("passive")=="contested"
    if not discriminated:
        issue="Can a spatial colocalization observable distinguish the competing mechanisms?"
        trigger="Prediction bands did not uniquely distinguish the synthetic observations."
    elif cid=="cycle-1":
        issue="Does diffusion alter the contribution of substrate-dependent catalyst motion?"
        trigger="Feedback was provisionally supported; transport is an unresolved competing influence."
    else:
        issue="Is the feedback advantage robust to finer spatial resolution and shorter coupling intervals?"
        trigger="Feedback remains supported in the selected diffusion regime; coupling discretization is unresolved."
    explanation=build_scientific_explanation(
      "Feedback changes conversion in the tested synthetic spatial system." if verdict.get("feedback")=="provisionally-supported" and verdict.get("passive")=="contested" else "The selected synthetic experiment does not uniquely distinguish both alternatives.",
      mechanisms=["catalyst motion","mass action scaled by local occupancy","periodic diffusion","first-harmonic feedback"],
      competing_hypotheses=list(labels),model_versions=list(versions.values()),
      supporting_observations=[row["id"] for row in ALL if row["cycle"]==cid and row["phase"]=="heldout"],
      assumptions=["reduced model units","heuristic bands","simulated held-out seeds"],
      scope="synthetic, no empirical discovery",unresolved_alternatives=["influence of diffusion","grid and coupling-step sensitivity","alternative force laws","empirical validity"])
    synthesis={"explanation":explanation.to_dict(),"validation_issues":validate_explanation(explanation),
       "evidence_fingerprint":evidence_fingerprint(observations=evaluation,model_versions=list(versions.values())),
       "next_question":issue,"next_question_trigger":trigger,
       "policy":"deterministic authored closure policy; not LLM-autogenerated discovery"}
    dump(out/"synthesize.json",synthesis)
    return {"id":cid,"question":question,"status":"completed","search":pred_table,"design":plan,"evaluation":evaluation,
      "synthesis":synthesis,"versions":versions,"snapshots":snapshot}

def main():
    base=Parameters(contrast=.85)
    # Equal-face provider substitution with exactly the same initial state and force history.
    a=execute(base,"package","feedback","parity","package","verification",6)
    b=execute(base,"abi","feedback","parity","abi","verification",6)
    parity={k:max(float(np.max(np.abs(np.asarray(x[k])-np.asarray(y[k])))) for x,y in zip(a["frames"],b["frames"])) for k in ("A","B","positions","force","conversion")}
    assert max(parity.values())<1e-9
    # Convergence diagnostic separate from the hypothesis experiment.
    coarse=execute(base,"abi","feedback","clock","dt050","verification",8)
    fine=execute(replace(base,interval=.25),"abi","feedback","clock","dt025","verification",16)
    convergence={"macro_interval_0.5":metric(coarse),"macro_interval_0.25":metric(fine),"absolute_conversion_difference":abs(metric(coarse)-metric(fine))}
    q1={"id":"q-catalyst-feedback","question":"Can substrate-directed catalyst motion explain faster conversion than passive thermal motion?","source":"authored"}
    c1=cycle("cycle-1",q1,base,"contrast",[.0,.45,.9])
    cycles=[c1]
    if c1["status"]=="completed" and c1["evaluation"]["verdicts"].get("feedback")=="provisionally-supported" and c1["evaluation"]["verdicts"].get("passive")=="contested":
        q2={"id":"q-diffusion-feedback","question":c1["synthesis"]["next_question"],"source":c1["synthesis"]["evidence_fingerprint"],"prior_verdicts":c1["evaluation"]["verdicts"]}
        c2=cycle("cycle-2",q2,replace(base,contrast=c1["design"]["design"]["invented_regime"]["contrast"]),"diffusion",[.02,.25],parents=[v["id"] for v in c1["versions"].values()])
        cycles.append(c2)
    summary={"scope":"synthetic verification; no empirical data","parity":parity,"parity_elapsed":{"package":a["seconds"],"abi":b["seconds"]},
       "coupling_convergence":convergence,"cycles":cycles,"run_count":len(ALL),
       "max_mass_error":max(r["max_mass_error"] for r in ALL),"runs":ALL}
    dump(OUT/"summary.json",summary);dump(OUT/"build-receipts.json",RECEIPTS);dump(OUT/"realizations.json",REALIZATIONS)
    print("DONE",len(ALL),[(c["status"],c.get("evaluation",{}).get("verdicts")) for c in cycles],flush=True)
if __name__=="__main__":main()
