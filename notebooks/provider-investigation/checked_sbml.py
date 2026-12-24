"""Checked provider substitution and an executed scientific study.

Use real released Viva UTC Steps inside a typed adapter; no replacement solver.
Provider engines are isolated in separate OS processes to avoid libSBML conflicts.
"""
from pathlib import Path
from dataclasses import asdict
import json, math, hashlib, sys, subprocess, time, os
import numpy as np
from bigraph_schema.assembly import ReactionRule, Absent
from bigraph_schema.checked import checked_tensor, checked_fill
from bigraph_schema.schema import Site
from bigraph_schema.contract import ProcessContract
from process_bigraph import Step, allocate_core
from process_bigraph.composite_spec import CompositeSpec
from viva_compiler import build, plan, materialize

N=21
PORTS={x:f"overwrite[array[({N}),float]]" for x in ("time","A","B")}
SCORE={"mass_error":"overwrite[float]","end_fraction":"overwrite[float]"}
# Both engines consume exact same SBML text and return concentrations at same grid.
def sbml(kf,kr,mechanism):
    reaction=lambda i,a,b,k: f'<reaction id="{i}" reversible="false"><listOfReactants><speciesReference species="{a}" stoichiometry="1" constant="true"/></listOfReactants><listOfProducts><speciesReference species="{b}" stoichiometry="1" constant="true"/></listOfProducts><kineticLaw><math xmlns="http://www.w3.org/1998/Math/MathML"><apply><times/><ci>c</ci><ci>{k}</ci><ci>{a}</ci></apply></math></kineticLaw></reaction>'
    species="".join(f'<species id="{s}" name="{s}" compartment="c" initialConcentration="{v}" hasOnlySubstanceUnits="false" boundaryCondition="false" constant="false"/>' for s,v in [("A",1),("B",0)])
    reverse=reaction("reverse","B","A","kr") if mechanism=="reversible" else ""
    return f'''<sbml xmlns="http://www.sbml.org/sbml/level3/version2/core" level="3" version="2"><model id="binding" timeUnits="second" extentUnits="mole" substanceUnits="mole"><listOfCompartments><compartment id="c" size="1" constant="true" spatialDimensions="3"/></listOfCompartments><listOfSpecies>{species}</listOfSpecies><listOfParameters><parameter id="kf" value="{kf}" constant="true"/><parameter id="kr" value="{kr}" constant="true"/></listOfParameters><listOfReactions>{reaction("forward","A","B","kf")}{reverse}</listOfReactions></model></sbml>'''

TRAJECTORY=ProcessContract(summary="Uniform time course; concentrations in SBML IDs A,B at 21 samples, initial total 1.",
 face={"inputs":{},"outputs":PORTS},
 coupling={"outputs":{k:{"quantity":"time" if k=="time" else "concentration","basis":"seconds" if k=="time" else "mole_per_model_volume","mode":"absolute"} for k in PORTS}})
class UTCAdapter(Step):
    """Only representation adapter; actual numerical call is to released Viva Step."""
    contract=TRAJECTORY
    config_schema={"model":{"_type":"string","_default":""},"duration":{"_type":"float","_default":4.0}}
    def inputs(self):return {}
    def outputs(self):return PORTS
    def initialize(self,config):self._provider=None
    def update(self,state):
        vals=self.trajectory()
        if any(v.shape!=(N,) or not np.isfinite(v).all() for v in vals.values()):
            raise ValueError("invalid provider trajectory face")
        if not np.allclose(vals["time"],np.linspace(0,self.config["duration"],N),rtol=0,atol=1e-8):
            raise ValueError("provider time grid mismatch")
        return vals

class TelluriumUTC(UTCAdapter):
    def trajectory(self):
        from viva_tellurium import TelluriumUTCStep
        c=self.config
        if self._provider is None:
            self._provider=TelluriumUTCStep({"model":c["model"],"model_format":"sbml","end_time":c["duration"],"n_points":N,"absolute_tolerance":1e-10,"relative_tolerance":1e-8},self.core)
        r=self._provider.update({"model_in":None})
        return {"time":np.asarray(r["time_series"]),**{k:np.asarray(r["species_trajectories"][k]) for k in ("A","B")}}

class CopasiUTC(UTCAdapter):
    def trajectory(self):
        from viva_copasi import CopasiUTCStep
        c=self.config
        if self._provider is None:
            self._provider=CopasiUTCStep({"model_source":c["model"],"time":c["duration"],"n_points":N,"method":"deterministic","absolute_tolerance":1e-10,"relative_tolerance":1e-8},self.core)
        r=self._provider.update({"species_concentrations":{},"species_counts":{},"model_in":None})["result"]
        values=np.asarray(r["values"])
        return {"time":np.asarray(r["time"]),**{k:values[:,r["columns"].index(k)] for k in ("A","B")}}

class ConservationLedger(Step):
    contract=ProcessContract(summary="Check conservation and measure final product fraction",face={"inputs":PORTS,"outputs":SCORE},
       coupling={"inputs":{k:{**v,"mode":"read"} for k,v in TRAJECTORY.coupling["outputs"].items()},
                 "outputs":{k:{"quantity":k,"mode":"absolute"} for k in SCORE}})
    def inputs(self):return PORTS
    def outputs(self):return SCORE
    def update(self,state):
        a,b,t=[np.asarray(state[k]) for k in ("A","B","time")]
        # An uninitialized Step can be visited before the provider; fail closed if no final trajectory.
        if t[-1]<=0: return {}
        err=float(np.max(np.abs(a+b-1)))
        if err>1e-6 or min(a.min(),b.min())<-1e-8:raise ValueError("mass/nonnegativity check failed")
        return {"mass_error":err,"end_fraction":float(b[-1])}

def make_core():
    c=allocate_core(strict=True)
    c.register_contract("SBML_UTC",TRAJECTORY)
    for cls in (TelluriumUTC,CopasiUTC,ConservationLedger):c.register_link(cls.__name__,cls)
    return c

def source_model(core,kf,kr,mechanism,duration):
    stores={k:{"_type":v} for k,v in {**PORTS,**SCORE}.items()}
    ledger={"_type":"step","address":"local:ConservationLedger","config":{},"inputs":{k:["obs",k] for k in PORTS},"outputs":{k:["obs",k] for k in SCORE}}
    body=checked_tensor({"obs":stores,"ledger":ledger},{"mechanism":Site()})
    body=checked_fill(core,body,{"mechanism":{"_type":"kinetic_network","sbml":sbml(kf,kr,mechanism),"end_time":duration}})
    spec=CompositeSpec(id="sbml-utc",name="Checked biochemical reaction network",state={"reactor":body},fidelity="real")
    source=spec.to_document(core=core,emit=False)["state"]
    edge={"_type":"step","address":{"_type":"site","_sort":"SBML_UTC"},"config":{"model":sbml(kf,kr,mechanism),"duration":duration},"inputs":{},"outputs":{k:["obs",k] for k in PORTS}}
    rule=ReactionRule(redex={"mechanism":{"_type":"kinetic_network"},"trajectory":Absent()},reactum={"trajectory":edge},label="elaborate kinetic network as a contract-sorted UTC capability")
    return source,rule

def run(backend,mechanism,duration,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    core=make_core();kr=.3 if mechanism=="reversible" else 0.;source,rule=source_model(core,.5,kr,mechanism,duration)
    sem={("reactor","obs",k):{a:b for a,b in v.items() if a!="mode"} for k,v in TRAJECTORY.coupling["outputs"].items()}
    sem.update({("reactor","obs",k):{"quantity":k} for k in SCORE})
    # Reuse existing checked compiler. Separate provider source/package pins from model.
    from importlib.metadata import version
    package="viva-tellurium" if backend=="tellurium" else "viva-copasi"
    handler="TelluriumUTC" if backend=="tellurium" else "CopasiUTC"
    pin={"distribution":package,"version":version(package),"solver":version("libroadrunner" if backend=="tellurium" else "python-copasi"),"sbml_sha256":hashlib.sha256(sbml(.5,kr,mechanism).encode()).hexdigest()}
    r=build(source,{"reactor/trajectory":{"handler":handler}},core,rules=[rule],abstract_types={"kinetic_network"},store_semantics=sem,source_pins=pin)
    (out/"build-receipt.json").write_text(json.dumps(asdict(r.receipt),indent=2))
    if r.realization is None:raise RuntimeError(r.receipt.findings)
    (out/"realization.json").write_text(r.realization.payload)
    start=time.perf_counter();comp=materialize(r.realization,plan(r.realization),core);comp.run(0.)
    obs=comp.state["reactor"]["obs"]
    data={k:np.asarray(obs[k],dtype=float) for k in PORTS}
    if data["time"][-1]<=0:raise RuntimeError("trajectory Step did not execute")
    total=float(np.max(np.abs(data["A"]+data["B"]-1)))
    k=.5+.3*(mechanism=="reversible")
    analytic=.5/k*(1-np.exp(-k*data["time"]))
    error=float(np.max(np.abs(data["B"]-analytic)))
    assert total<=1e-6 and error<=1e-6 and abs(float(obs["end_fraction"])-data["B"][-1])<1e-8
    result={"backend":backend,"mechanism":mechanism,"duration":duration,"package_pin":pin,"realization_id":r.realization.id,
            "mass_error":total,"analytic_max_error":error,"end_fraction":float(obs["end_fraction"]),"seconds":time.perf_counter()-start,
            "trajectory":{k:v.tolist() for k,v in data.items()}}
    (out/"result.json").write_text(json.dumps(result,indent=2));return result

def isolated(backend,mechanism,duration,out):
    sub=subprocess.run([sys.executable,str(Path(__file__).resolve()),"run",backend,mechanism,str(duration),str(out)],capture_output=True,text=True)
    if sub.returncode:raise RuntimeError(sub.stdout+sub.stderr)
    return json.loads((Path(out)/"result.json").read_text())
if __name__=="__main__":
    if sys.argv[1]=="run":print(json.dumps(run(sys.argv[2],sys.argv[3],float(sys.argv[4]),sys.argv[5])))
    elif sys.argv[1]=="batch":
        out=Path(sys.argv[3]); results=[]
        for t in (2.,4.,8.):
            for m in ("reversible","irreversible"):
                results.append(run(sys.argv[2],m,t,out/f"{m}-{t:g}"))
        (out/"batch.json").write_text(json.dumps(results,indent=2))

