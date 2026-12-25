"""Two cycles of real Discovery Engine planning and native model execution.

The scientific policy, question, candidate mechanisms and intervention domain
are authored. The engine runs its own design and canonical budget planner;
the native adapter executes the reserved run specs; evaluation and synthesis
consume measured simulated traces. No empirical validation is claimed.
"""
from __future__ import annotations
from pathlib import Path
from dataclasses import asdict,replace
from hashlib import sha256
import json,time,statistics
import numpy as np
from scale_model import *
from discovery_engine.phases.hypothesis_proposal import build_hypothesis_proposal,promote_to_hypothesis
from discovery_engine.phases.model_architect import ModelBuildRequest,choose_acquisition_route,model_version
from discovery_engine.phases.experiment_search import ExperimentSearchSpace,design_by_invention
from discovery_engine.phases.experiment_plan import plan_experiments,CANDIDATE,REFERENCE
from discovery_engine.phases.experiment_design import register_prediction,commit_decision_rule
from discovery_engine.phases.evaluation import evaluate_claim_support
from discovery_engine.phases.scientific_explanation import build_scientific_explanation,validate_explanation,evidence_fingerprint
from discovery_engine.integration.native_execution import execute_native_batch
from viva_emitters.parquet_emitter import ParquetEmitter
from viva_emitters import RunReader
OUT=HERE/"evidence/investigation"
OUT.mkdir(parents=True,exist_ok=True)
SEEDS=[101,102,103,104]
HELD=[501,502,503,504,505,506]
ROLES=[{"name":"directed","role":"treatment"},{"name":"passive","role":"matched_baseline"},{"name":"reaction_off","role":"negative_control"}]
ALL=[];COMPILES=[]
CORE=None
def write(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(payload,indent=2,allow_nan=False))
def params(base,update):return replace(base,**update)
def vals(rows,measure):return [float(r["measurements"][measure]) for r in rows]
def stat(rows,measure):
    v=vals(rows,measure);return {"mean":float(np.mean(v)),"sd":float(np.std(v,ddof=1)) if len(v)>1 else 0.,"n":len(v),"values":v}
def readout(plan,directory,trace):
    by={m.id:m for m in plan.modules};fields=np.fromfile(directory/"snapshot-fields.bin",dtype="float64").reshape(by["world.diffusion_edge"].outputs["fields"][1])
    occ=np.fromfile(directory/"snapshot-occupancy.bin",dtype="int64").reshape(by["world.sense_edge"].outputs["occupancy"][1])
    types=np.fromfile(directory/"snapshot-types.bin",dtype="int64");n=int(occ.sum())
    if n!=len(types) or n!=int(trace[-1]["particle_count"]) or not np.isfinite(fields).all() or fields.min()<-1e-9:raise ValueError("field/particle ledger")
    for z in (0,1):
        if occ[z].sum()!=np.count_nonzero(types==z+1):raise ValueError("catalyst type ledger")
    mass=float(fields.sum());err=max(float(r["mass_error"]) for r in trace)/mass
    if err>1e-8 or any(int(r["md_tick"])!=int(r["ticks"]) or int(r["reaction_tick"])!=int(r["ticks"]) or int(r["diff_tick"])!=int(r["ticks"]) for r in trace):raise ValueError("mass or clock")
    return {"alignment1":float((fields[0]*occ[0]).sum()/occ[0].sum()/fields[0].mean()),
            "alignment2":float((fields[1]*occ[1]).sum()/occ[1].sum()/fields[1].mean()),
            "relative_mass_error":err,"initially_nonnegative":float(fields.min()>=-1e-9)}
READOUT_ID="cascade-colocalization/v1:"+sha256(Path(__file__).read_bytes()).hexdigest()
def base_config(base):
    x=asdict(base);x.pop("seed");return x
def intervention(base,update):
    return {k:v for k,v in update.items() if base_config(base).get(k)!=v}
def make_req(template,base,update,seed,role,measure,pref):
    return {"model":template.id,"intervention":intervention(base,update),"initial_state":base_config(base),
      "protocol":"spatial-cascade-fixed-barrier/v1","horizon":base.blocks*base.block,"solver":"native-abi-v1",
      "measure":measure,"role":role,"seed":seed,"prediction_ref":pref}
def run_batch(label,template,base,requests,budget,*,record=True):
    # Only authoritative planner output may execute. Empty base arm and
    # explicit controls are present; plan retains all distinct seed replicates.
    desired={"baseline":[{"params":base_config(base)}],"observables":["conversion","alignment1","alignment2"]}
    planned=plan_experiments(requests,study_spec=desired,budget=budget)
    write(OUT/label/"planner.json",planned)
    if not planned["validation"]["complete"] or planned["stop"]:raise RuntimeError(planned)
    def bind(spec,rep,folder):
        assert spec["initial_state"]==base_config(base) and spec["horizon"]==base.blocks*base.block
        p=replace(base,seed=rep["seed"],**spec["intervention"])
        plan,_=bind_template(p,template,folder,OUT/"initial-assets")
        return plan
    rows=execute_native_batch(planned,host=BUILD/"viva-host",bind=bind,output_dir=OUT/label/"runs",readout=readout,readout_id=READOUT_ID)
    for r in rows:
        r["batch"]=label;r["particles"]=base.n
    write(OUT/label/"records.json",rows)
    if record:ALL.extend(rows)
    print(label,"runs",len(rows),"range",min(vals(rows,requests[0]["measure"])),max(vals(rows,requests[0]["measure"])),"runtime",round(sum(r["execute_seconds"] for r in rows),3),flush=True)
    return rows,planned
def pick(rows,base,update):
    iv=intervention(base,update)
    s=[r for r in rows if r["intervention"]==iv]
    if not s:raise ValueError("missing canonical run "+str(iv))
    return s
def setup_template(base,label):
    global CORE
    start=time.perf_counter();CORE,r,t,ct,_=compile_model(base,deferred=True);elapsed=time.perf_counter()-start
    COMPILES.append({"particles":base.n,"template_id":t.id,"realization_id":r.realization.id,"compile_seconds":ct,"elapsed_seconds":elapsed,"structural_bytes":len(r.realization.payload.encode())})
    write(OUT/label/"template.json",{"template_id":t.id,"plan":asdict(t.plan),"slots":t.slots,"libraries":t.libraries})
    (OUT/label/"realization.json").write_text(r.realization.payload)
    write(OUT/label/"build-receipt.json",asdict(r.receipt))
    print("compiled",label,base.n,ct,flush=True)
    return t
def persist_trace(row,cycle):
    """Existing ecosystem emitter / reader round-trip; not a new storage format."""
    import csv
    trace=list(csv.DictReader((Path(row["artifact_dir"])/"trajectory.csv").open()))
    em=ParquetEmitter({"out_dir":str(OUT/"parquet"),"threaded":False,"batch_size":32,
      "partitioning_keys":["experiment_id","variant","lineage_seed","generation","agent_id"],
      "metadata":{"experiment_id":cycle,"variant":0,"lineage_seed":row["replicate"]["seed"],"generation":1,"agent_id":"world","realization_id":row["realization_id"]}},CORE)
    try:
        for f in trace:em.update({"global_time":int(f["ticks"])*DT,"conversion":float(f["conversion"]),"mass_error":float(f["mass_error"])})
        em.close(success=True)
    except Exception:em.close(success=False);raise
    result=RunReader.open(str(OUT/"parquet"/cycle)).series("conversion")
    v=result["value" if "value" in result.columns else "conversion"].to_numpy()
    assert len(v)==len(trace) and abs(float(v[-1])-row["measurements"]["conversion"])<1e-12
    return {"rows":len(v),"last_conversion":float(v[-1]),"record_id":row["record_id"]}
def cycle(cid,question,base,t,*,measure,alternatives,axis,levels,parents=(),scale_template=None):
    root=OUT/cid;root.mkdir(exist_ok=True);write(root/"question.json",question)
    proposals={};hyps=[];labels={};versions={}
    for name,a in alternatives.items():
        prop=build_hypothesis_proposal(a["statement"],mechanism=a["mechanism"],
          predictions=[{"observable":measure,"expected":{"low":0.,"high":10. if measure.startswith("alignment") else 1.},"falsifier":"Held-out simulated measurement outside precommitted band"}],
          assumptions=["fixed catalyst populations","reduced units","periodic spatial domain"],
          alternatives=["transport effects","reaction-limited effects"],provenance={"trigger":question["id"],"by":"deterministic authored scientific policy"})
        prop["study"]=cid;h=promote_to_hypothesis(prop);h["study"]=cid
        proposals[name]=prop;hyps.append(h);labels[h["id"]]=name
        versions[name]=model_version("spatial-native-cascade",{**base_config(base),**a["params"],"template_id":t.id},
          parent_ids=list(parents),origin={"kind":"authored","question":question["id"]})
    write(root/"hypotheses.json",{"proposals":proposals,"hypotheses":hyps})
    req=ModelBuildRequest(question_id=question["id"],required_mechanisms=["molecular_dynamics","reaction_kinetics","diffusion","feedback_coupling"],
      required_observables=["conversion","alignment1","alignment2"],candidate_formalisms=["MD","ODE","PDE"],validation=["paired native/provider parity","mass","clock","held-out seeds"])
    cat=[{"id":"viva-lammps-native","composite":"pbg_lammps.native","capability":["molecular_dynamics"],"package":"viva-lammps"},
        {"id":"spatio-flux-reaction","composite":"spatio_flux.native:reaction","capability":["reaction_kinetics"],"package":"spatio-flux"},
        {"id":"spatio-flux-diffusion","composite":"spatio_flux.native:diffusion","capability":["diffusion"],"package":"spatio-flux"},
        {"id":"spatio-flux-sense","composite":"spatio_flux.native:sense","capability":["feedback_coupling"],"package":"spatio-flux"}]
    write(root/"model.json",{"request":req,"routes":choose_acquisition_route(req,cat),"versions":versions,"template":t.id})
    # Canonical batch of candidate predictions. The baseline is shared by
    # hypotheses and seed replicates remain distinct. Build only once.
    requests=[]
    for seed in SEEDS:
        for h in hyps:
            requests.append(make_req(t,base,{},seed,CANDIDATE,measure,"shared-baseline:"+h["id"]))
        for name,a in alternatives.items():
            hid=next(h["id"] for h in hyps if labels[h["id"]]==name)
            for val in levels:
                requests.append(make_req(t,base,{**a["params"],axis:val},seed,CANDIDATE,measure,"candidate:"+hid+":"+str(val)))
    pred,plan1=run_batch(cid+"/candidate",t,base,requests,budget=60)
    lookup={};pred_table=[]
    for name,a in alternatives.items():
        for val in levels:
            rows=pick(pred,base,{**a["params"],axis:val});st=stat(rows,measure)
            u=max(st["sd"],.001 if measure=="conversion" else .015)
            lookup[(name,val)]={"value":st["mean"],"uncertainty":u}
            pred_table.append({"hypothesis":name,axis:val,**st,"uncertainty":u,"records":[r["record_id"] for r in rows]})
    def predict(h,regime):return lookup[(labels[h["id"]],regime[axis])]
    space=ExperimentSearchSpace(interventions=[{"parameter":axis,"values":levels}],observables=[measure],
      controls=ROLES[1:],model_versions=list(versions.values()),replicates=len(SEEDS))
    design=design_by_invention({"hypotheses":hyps},cid,space,predict=predict,arms=ROLES,min_score=.06)
    write(root/"search.json",{"space":space.to_dict(),"prediction_table":pred_table,"result":design})
    common={"id":cid,"question":question,"measure":measure,"axis":axis,"prediction_table":pred_table,"design":design,"model_versions":versions,
          "candidate_requests":len(requests),"candidate_runs":len(pred),"candidate_allocation":plan1["allocation"]["reserved_cost"]}
    if design["design"] is None:
        # Legitimate closure into a new question: no fabricated held-out data.
        nxt={"question":"Can a more direct spatial observable distinguish catalyst guidance from passive redistribution?","reason":design["abstention"],"source":sha256(json.dumps(design,sort_keys=True).encode()).hexdigest()}
        write(root/"synthesize.json",nxt);return {**common,"status":"abstained","synthesis":nxt}
    regime=design["design"]["invented_regime"];chosen=regime[axis]
    registered=[];ph=[]
    for h in hyps:
        name=labels[h["id"]];p=lookup[(name,chosen)]
        band=max(2*p["uncertainty"],.002 if measure=="conversion" else .03)
        hb={**h,"predictions":[{"observable":measure,"when":regime,"expected":{"low":max(0.,p["value"]-band),"high":p["value"]+band}}]}
        ph.append(hb)
        registered.extend({**r,"label":name,"model_version":versions[name]["id"]} for r in register_prediction(hb,measure))
    rule=commit_decision_rule(ph,measure)
    arms={name:{**a["params"],axis:chosen} for name,a in alternatives.items()}
    arms["passive"]={**arms.get("passive",{}),"gain":0.,"gain2":0.,axis:chosen}
    arms["reaction_off"]={"gain":0.,"gain2":0.,"rate1":0.,"rate2":0.,**({axis:chosen} if axis!="rate2" else {})}
    target=next(iter(alternatives))
    # The simulated reference is the dual-guidance intervention in the
    # known model family: independent random seeds, not a measured biology oracle.
    prereg={"regime":regime,"registered_predictions":registered,"decision_rule":rule,"arms":arms,
      "reference_arm":target,"seeds":HELD,"scope":"simulated held-out reference; heuristic +/- 2 sample SD bands, not calibrated CIs; predictions fixed before execution"}
    write(root/"preregistration.json",prereg)
    reqs=[]
    for seed in HELD:
        reqs.append(make_req(t,base,{},seed,REFERENCE,measure,"shared-control"))
        for name,iv in arms.items():
            for r in registered:
                # One measurement can evaluate all predictions at the same condition.
                reqs.append(make_req(t,base,iv,seed,REFERENCE,measure,r["id"]))
    heldout_request_count=len(reqs)
    held,plan2=run_batch(cid+"/heldout",t,base,reqs,budget=36)
    grouped={name:pick(held,base,iv) for name,iv in arms.items()}
    assert max(vals(grouped["reaction_off"],"conversion"))<1e-10
    observed=stat(grouped[target],measure);verdicts={}
    for p in registered:
        inside=p["expected"]["low"]<=observed["mean"]<=p["expected"]["high"]
        verdicts[p["label"]]=evaluate_claim_support({"net":1 if inside else -1},"provisional",has_quantitative=True)
    measures={name:{m:stat(rows,m) for m in ("conversion","alignment1","alignment2")} for name,rows in grouped.items()}
    transfer=None
    if scale_template is not None:
        large=replace(base,side=128,grid=128);lt=scale_template
        reqs=[]
        for seed in HELD[:3]:
            reqs.append(make_req(lt,large,{},seed,REFERENCE,measure,"shared-control"))
            for name,iv in arms.items():
                if name=="reaction_off":continue
                reqs.append(make_req(lt,large,iv,seed,REFERENCE,measure,"scale-check:"+name))
        big,_=run_batch(cid+"/scale-transfer",lt,large,reqs,budget=18)
        transfer={name:{m:stat(pick(big,large,iv),m) for m in ("conversion","alignment1","alignment2")} for name,iv in arms.items() if name!="reaction_off"}
    contrast=next(n for n in alternatives if n!=target)
    support=verdicts.get(target)=="provisionally-supported" and verdicts.get(contrast)=="contested"
    effect={m:measures[target][m]["mean"]-measures[contrast][m]["mean"] for m in ("conversion","alignment1","alignment2")}
    # Paired-seed differences preserve seed pairing; descriptive, no p-value claims.
    paired={m:[a-b for a,b in zip(vals(grouped[target],m),vals(grouped[contrast],m))] for m in effect}
    evaluation={"observed":observed,"verdicts":verdicts,"arm_statistics":measures,"paired_effects":paired,"effect":effect,
       "scale_transfer":transfer,"reference_authority":"simulated","emitter_readback":persist_trace(grouped[target][0],cid)}
    write(root/"evaluate.json",evaluation)
    obs=[{"id":r["record_id"],"observable":measure,"value":r["measurements"][measure],"result":"simulated"} for r in held]
    fingerprint=evidence_fingerprint(observations=obs,model_versions=list(versions.values()))
    if cid=="cycle-1":
        if support:
            next_question="Does guidance of the second catalyst independently improve C production, and which second-stage reaction rates reveal its contribution?"
            reason="Held-out colocalization distinguished guidance from passive motion; conversion alone does not identify the downstream mechanism."
        else:
            next_question="Can guidance of both catalyst populations be distinguished from guidance of the first alone by C production across second-stage reaction rates?"
            reason="First-cycle prediction bands did not uniquely discriminate; a different intervention and downstream observable are required."
    else:
        next_question="Do the predicted guidance effects survive a change in exchange interval, spatial resolution, and independent experimental observations?"
        reason="Numerical sensitivity and empirical validity remain unresolved regardless of synthetic discrimination."
    expl=build_scientific_explanation(
      f"The registered {measure} predictions {'distinguish' if support else 'do not uniquely distinguish'} {target} and {contrast} in this simulated system.",
      mechanisms=["mobile catalysts","occupancy-scaled first-order cascade","explicit diffusion","first-harmonic guidance"],
      competing_hypotheses=[h["id"] for h in hyps],model_versions=list(versions.values()),supporting_observations=[o["id"] for o in obs],
      assumptions=["synthetic reference","held-out random seeds","heuristic prediction bands"],
      scope="in silico only",unresolved_alternatives=["coupling convergence","empirical validity","other force laws"])
    syn={"explanation":expl.to_dict(),"validation_issues":validate_explanation(expl),"evidence_fingerprint":fingerprint,
      "next_question":next_question,"next_question_trigger":reason,"policy":"authored conditional closure; actual engine selects experiment"}
    write(root/"synthesize.json",syn)
    print(cid,"chosen",regime,"effect",effect,"verdicts",verdicts,flush=True)
    return {**common,"status":"completed","preregistration":prereg,"evaluation":evaluation,"synthesis":syn,
      "heldout_requests":heldout_request_count,"heldout_runs":len(held),"selected_record":grouped[target][0]["record_id"],"record_dir":grouped[target][0]["artifact_dir"]}
def main():
    start=time.perf_counter()
    base=Params(side=64,grid=64,blocks=8,block=50,gain=0.,gain2=0.,diffusion=.08)
    t=setup_template(base,"template-64")
    lt=setup_template(replace(base,side=128,grid=128),"template-128")
    alts={"dual_guidance":{"params":{"gain":10.,"gain2":10.},"statement":"Substrate-guided catalyst movement increases local substrate colocalization.","mechanism":"substrate first harmonic biases each catalyst population"},
          "passive":{"params":{"gain":0.,"gain2":0.},"statement":"Passive thermal redistribution explains observed colocalization.","mechanism":"uncoupled thermal particle motion"}}
    c1=cycle("cycle-1",{"id":"q-guidance","question":"When does substrate guidance produce greater catalyst–substrate colocalization than passive thermal motion?","source":"authored"},base,t,measure="alignment1",alternatives=alts,axis="diffusion",levels=[.015,.08,.35,.7],scale_template=lt)
    # A new question is a function of the first cycle's evidence, not a fixed
    # independent second notebook experiment.
    if c1["status"]=="completed":
        nextq={"id":"q-downstream","question":c1["synthesis"]["next_question"],"source":c1["synthesis"]["evidence_fingerprint"],"trigger":c1["synthesis"]["next_question_trigger"]}
        diff=c1["preregistration"]["regime"]["diffusion"]
    else:
        nextq={"id":"q-downstream","question":"Does second-catalyst guidance change downstream product formation under different reaction rates?","source":c1["synthesis"]["source"],"trigger":"prior experiment abstained; downstream observable tests alternative mechanism"};diff=.08
    # One template is reusable across different solver configs and initial states.
    base2=replace(base,diffusion=diff)
    alts2={"dual_guidance":{"params":{"gain":10.,"gain2":10.},"statement":"Following both substrate fields independently improves final C production.","mechanism":"second catalyst is guided toward intermediate B"},
           "first_only":{"params":{"gain":10.,"gain2":0.},"statement":"First-catalyst guidance explains product conversion without second-catalyst guidance.","mechanism":"only first catalyst responds to A; second is passive"}}
    c2=cycle("cycle-2",nextq,base2,t,measure="conversion",alternatives=alts2,axis="rate2",levels=[.08,.2,.38,.7,1.2],parents=[v["id"] for v in c1["model_versions"].values()],scale_template=lt)
    summary={"scope":"synthetic reduced-unit scientific inquiry; no empirical discovery","engine":"viva-discovery-engine 0.9.10 with main Increment 4 planner, budget, utility source overlay","cycles":[c1,c2],"templates":COMPILES,
       "actual_runs":len(ALL),"unique_record_ids":len({r["record_id"] for r in ALL}),"unique_execution_ids":len({r["execution_id"] for r in ALL}),
       "max_relative_mass_error":max(r["measurements"]["relative_mass_error"] for r in ALL),
       "total_seconds":time.perf_counter()-start,"runs":ALL}
    write(OUT/"summary.json",summary)
    print("DONE",summary["actual_runs"],summary["total_seconds"],flush=True)
if __name__=="__main__":main()
