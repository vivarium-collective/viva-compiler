"""Coupled spatial catalyst/substrate model on the existing Vivarium stack.

A: substrate, B: product (equal model-volume bins). Catalyst particles in
LAMMPS accelerate A->B; A gradients attract the particle catalysts. All units
are reduced model units, not an atomistic chemistry model.
"""
from dataclasses import dataclass,asdict,replace
from functools import lru_cache
from pathlib import Path
from importlib.metadata import version
from hashlib import sha256
from tempfile import TemporaryDirectory
import math,json,time
import numpy as np
from bigraph_schema.schema import Site
from bigraph_schema.assembly import ReactionRule,Absent
from bigraph_schema.checked import checked_tensor,checked_fill
from bigraph_schema.contract import ProcessContract
from process_bigraph import Process,allocate_core
from process_bigraph.composite_spec import CompositeSpec
from viva_compiler import build,plan,materialize
from pbg_lammps.model import LammpsModel,LammpsModelProcess,register_model
from viva_tellurium import TelluriumProcess
# Import the published transport leaf without loading optional Workbench registries.
# Same source bytes as the installed Spatio-Flux wheel; no numerical changes.
from importlib.metadata import distribution
import importlib.util
_sp=distribution("spatio-flux").locate_file("spatio_flux/processes/diffusion_advection.py")
_spec=importlib.util.spec_from_file_location("spatio_flux_transport_leaf",_sp)
_transport=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_transport)
DiffusionAdvection=_transport.DiffusionAdvection

G=6; N=64; L=8.; DT=.005; BLOCK=100; MACRO=DT*BLOCK
XY=(np.arange(G)+.5)*L/G
XX,YY=np.meshgrid(XY,XY)
PINS={"bigraph-schema":"175dda94e5e40704c2b24f640d94a3dfb9ff399a",
      "process-bigraph":"131d59c1a7bb0101852fac8e964a562b6698b532",
      "viva-compiler":"c0c899ba125881329e4d70d627e02386814653b7",
      "viva-lammps-commit":"b7011d0419949f8499ed449ef776ef5c188b67d2"}
@dataclass(frozen=True)
class Parameters:
    seed:int=101
    feedback:float=4.
    contrast:float=.85
    diffusion:float=.06
    temperature:float=.25
    rate:float=.25
    interval:float=MACRO
    def __post_init__(self):
        if not (1<=self.seed<1000000 and 0<=self.feedback<=10 and 0<=self.contrast<=.95
                and 0<=self.diffusion<=.5 and .05<=self.temperature<=1
                and 0<=self.rate<=1 and self.interval in (.25,.5,1.)):
            raise ValueError("unsupported parameters")
    def substrate(self):
        # Nonnegative localized periodic patch; shared total across contrasts.
        u=np.exp(2.5*(np.cos(2*np.pi*(XX-2)/L)+np.cos(2*np.pi*(YY-4)/L)))
        return (1-self.contrast)+self.contrast*u/u.mean()

POS=f"overwrite[array[{N}|2,float]]"
FIELD=f"overwrite[array[{G}|{G},float]]"
FORCE="overwrite[array[(4),float]]"
CLOCK="overwrite[float]"
MD_IN={"force":FORCE}; MD_OUT={"positions":POS,"md_time":CLOCK}
CHEM_IN={"positions":POS,"A":FIELD,"B":FIELD}
CHEM_OUT={"A":FIELD,"B":FIELD,"force":FORCE,"occupancy":FIELD,"chem_time":CLOCK,"mass_error":CLOCK,"conversion":CLOCK}

def semantics(k):
    return {"quantity":k,"basis":"reduced_model_units","frame":"periodic_xy"} 
def contract(name,ins,outs):
    return ProcessContract(summary=name,face={"inputs":ins,"outputs":outs},coupling={
      "inputs":{k:{**semantics(k),"mode":"read"} for k in ins},
      "outputs":{k:{**semantics(k),"mode":"absolute"} for k in outs}})
MD_CONTRACT=contract("Resident catalyst motion; feedback force coefficients from substrate field.",MD_IN,MD_OUT)
CHEM_CONTRACT=contract("Reaction/diffusion: A+B conserved; substrate-dependent feedback.",CHEM_IN,CHEM_OUT)

def force_coeff(A,gain):
    k=2*np.pi/L
    a,b=2*np.mean(A*np.cos(k*XX)),2*np.mean(A*np.sin(k*XX))
    c,d=2*np.mean(A*np.cos(k*YY)),2*np.mean(A*np.sin(k*YY))
    # F = gain * grad of first Fourier harmonic; order cos x,sin x,cos y,sin y.
    return gain*k*np.array([b,-a,d,-c])

def script(p):
    k=2*np.pi/L
    return f"""units lj
dimension 2
boundary p p p
atom_style atomic
lattice sq 1.0
region box block 0 {L} 0 {L} -0.5 0.5 units box
create_box 1 box
create_atoms 1 box
mass 1 1.0
pair_style soft 1.0
pair_coeff * * 5.0
neighbor 0.3 bin
neigh_modify every 1 delay 0 check yes
timestep {DT}
velocity all create {p.temperature} {p.seed+1} mom yes rot no dist gaussian
fix integrate all nve
fix thermal all langevin {p.temperature} {p.temperature} 0.5 {p.seed+2}
variable ax equal 0.0
variable bx equal 0.0
variable ay equal 0.0
variable by equal 0.0
variable fx atom v_ax*cos({k}*x)+v_bx*sin({k}*x)
variable fy atom v_ay*cos({k}*y)+v_by*sin({k}*y)
fix feedback all addforce v_fx v_fy 0.0
fix planar all enforce2d
thermo 100000000
thermo_style custom step atoms temp
run 0
"""
class CatalystPlugin(LammpsModel):
    def build_data(self,params):return None,""
    def build_script(self,params,data_path):return script(Parameters(**params))
    def ports(self):return MD_IN,MD_OUT
    def on_step(self,lmp,inputs,interval):
        coeff=np.asarray(inputs["force"],float)
        if coeff.shape!=(4,) or not np.isfinite(coeff).all():raise ValueError("bad force")
        for k,v in zip(("ax","bx","ay","by"),coeff):lmp.command(f"variable {k} equal {v:.17g}")
    def read_observables(self,lmp):
        assert int(lmp.get_natoms())==N
        pos=np.ctypeslib.as_array(lmp.gather_atoms("x",1,3)).reshape(N,3)[:,:2].copy()
        return {"positions":pos%L,"md_time":float(lmp.get_thermo("step"))*DT}
register_model("spatial-catalyst",CatalystPlugin)

class CatalystMD(LammpsModelProcess):
    contract=MD_CONTRACT
    @classmethod
    def static_face(cls,config):return {"inputs":MD_IN,"outputs":MD_OUT}

class NativeCatalystMD(Process):
    """Same generated LAMMPS script; alternative provider via C ABI.
    This is NOT the all-native host: PBG's Python scheduler drives the module.
    """
    contract=MD_CONTRACT
    config_schema=CatalystMD.config_schema
    @classmethod
    def static_face(cls,config):return {"inputs":MD_IN,"outputs":MD_OUT}
    def inputs(self):return MD_IN
    def outputs(self):return MD_OUT
    def initialize(self,config):self.kernel=None;self.tmp=None
    def initial_state(self):
        from native_bridge import NativeKernel
        self.tmp=TemporaryDirectory(prefix="spatial-catalyst-")
        path=Path(self.tmp.name)/"model.in";path.write_text(script(Parameters(**self.config["params"])))
        self.kernel=NativeKernel(path)
        return self.kernel.snapshot()
    def update(self,state,interval):
        if self.kernel is None:self.initial_state()
        return self.kernel.advance(state["force"],round(interval/DT))
    def close(self):
        if self.kernel:self.kernel.close()
        if self.tmp:self.tmp.cleanup()

def occupancy(pos):
    # nearest-grid-cell deposition conserves particle number exactly
    ix=np.floor(np.asarray(pos)%L/L*G).astype(int)
    count=np.bincount(ix[:,1]*G+ix[:,0],minlength=G*G).reshape(G,G)
    assert int(count.sum())==N
    return count.astype(float)

def antimony():
    lines=["model catalyst_field()","compartment cell=1;"]
    for i in range(G*G):
        lines += [f"species A{i} in cell, B{i} in cell;",f"A{i}=1; B{i}=0; k{i}=0.25;",
                  f"J{i}: A{i} -> B{i}; k{i}*A{i};"]
    return "\n".join(lines+["end"])

class FieldChemistry(Process):
    contract=CHEM_CONTRACT
    config_schema={k:{"_type":"integer" if type(v) is int else "float","_default":v} for k,v in asdict(Parameters()).items()}
    def inputs(self):return CHEM_IN
    def outputs(self):return CHEM_OUT
    def initialize(self,config):self.rr=None;self.transport=None;self.t=0.
    def update(self,state,interval):
        p=Parameters(**self.config)
        if not math.isclose(interval,p.interval,abs_tol=1e-9):raise ValueError("wrong coupling clock")
        if self.rr is None:
            self.rr=TelluriumProcess({"model":antimony(),"model_format":"antimony","bulk_species":True,
              "relative_tolerance":1e-9,"absolute_tolerance":1e-11},self.core)
            self.rr._build()
            self.ids=list(self.rr._species_ids)
            self.transport=DiffusionAdvection({"n_bins":(G,G),"bounds":(L,L),"default_diffusion_rate":p.diffusion,
             "boundary_conditions":{"default":{"x":{"type":"periodic"},"y":{"type":"periodic"}}},"clip_negative":False},self.core)
        occ=occupancy(state["positions"])
        a,b=np.asarray(state["A"]),np.asarray(state["B"])
        species={**{f"A{i}":v for i,v in enumerate(a.flat)},**{f"B{i}":v for i,v in enumerate(b.flat)}}
        rates={f"k{i}":p.rate*v/(N/(G*G)) for i,v in enumerate(occ.flat)}
        result=self.rr.update({"species":np.array([species[k] for k in self.ids]),"parameters_in":rates},interval)
        values=dict(zip(self.ids,result["species"]))
        reacted={k:np.array([values[f"{k}{i}"] for i in range(G*G)]).reshape(G,G) for k in ("A","B")}
        delta=self.transport.update({"fields":reacted},interval)["fields"]
        a,b=(reacted[k]+delta[k] for k in ("A","B"))
        mass_error=abs(float((a+b).sum())-G*G)
        if mass_error>1e-6 or min(a.min(),b.min())<-1e-8 or not np.isfinite(a+b).all():
            raise RuntimeError(f"Invalid reaction-diffusion state, mass error={mass_error}")
        self.t+=interval
        if abs(result["time"]-self.t)>1e-8:raise RuntimeError("RoadRunner clock mismatch")
        return {"A":a,"B":b,"force":force_coeff(a,p.feedback),"occupancy":occ,"chem_time":self.t,
                "mass_error":mass_error,"conversion":float(b.sum()/(G*G))}

@lru_cache(maxsize=1)
def make_core():
    core=allocate_core(strict=True)
    core.register_contract("CatalystMD",MD_CONTRACT);core.register_contract("SpatialChemistry",CHEM_CONTRACT)
    core.register_link("CatalystMD",CatalystMD);core.register_link("NativeCatalystMD",NativeCatalystMD);core.register_link("FieldChemistry",FieldChemistry)
    return core

def build_model(p,backend="package"):
    core=make_core()
    a=p.substrate()
    defaults={"A":a.tolist(),"B":np.zeros_like(a).tolist(),"force":force_coeff(a,p.feedback).tolist(),
       "positions":np.zeros((N,2)).tolist(),"occupancy":np.zeros_like(a).tolist(),"md_time":0.,"chem_time":0.,"mass_error":0.,"conversion":0.}
    types={**MD_IN,**MD_OUT,**CHEM_IN,**CHEM_OUT}
    stores={k:{"_type":t,"_default":defaults[k]} for k,t in types.items()}
    world=checked_fill(core,checked_tensor({"stores":stores},{"motion":Site(),"chemistry":Site()}),
         {"motion":{"_type":"catalyst_motion","count":N},"chemistry":{"_type":"substrate_conversion","resolution":G}})
    source=CompositeSpec(id="spatial-catalyst",name="Catalyst motion with spatial reaction-diffusion",state={"world":world},fidelity="real").to_document(core=core,emit=False)["state"]
    def edge(sort,config,ins,outs):
        return {"_type":"process","address":{"_type":"site","_sort":sort},"interval":p.interval,"config":config,
          "inputs":{k:["stores",k] for k in ins},"outputs":{k:["stores",k] for k in outs}}
    rules=[ReactionRule(redex={"motion":{"_type":"catalyst_motion"},"md":Absent()},reactum={"md":edge("CatalystMD",{"model":"spatial-catalyst","params":asdict(p)},MD_IN,MD_OUT)},label="realize catalyst particles"),
           ReactionRule(redex={"chemistry":{"_type":"substrate_conversion"},"rd":Absent()},reactum={"rd":edge("SpatialChemistry",asdict(p),CHEM_IN,CHEM_OUT)},label="realize spatial biochemical dynamics")]
    pins={**PINS,**{k:version(k) for k in ("viva-lammps","lammps","viva-tellurium","libroadrunner","spatio-flux")},
          "antimony_sha256":sha256(antimony().encode()).hexdigest(),
          "document_audit_sha256":sha256(Path(__import__("process_bigraph.document_audit",fromlist=["x"]).__file__).read_bytes()).hexdigest(),
          "spatio_flux_transport_sha256":sha256(Path(_sp).read_bytes()).hexdigest()}
    if backend not in ("package","abi"):raise ValueError(backend)
    if backend=="abi":
        from native_bridge import LIB
        pins["native_module_sha256"]=sha256(LIB.read_bytes()).hexdigest()
    r=build(source,{"world/md":{"handler":"NativeCatalystMD" if backend=="abi" else "CatalystMD"},"world/rd":{"handler":"FieldChemistry"}},core,rules=rules,
        abstract_types={"catalyst_motion","substrate_conversion"},store_semantics={("world","stores",k):semantics(k) for k in stores},source_pins=pins)
    if r.realization is None:raise RuntimeError(r.receipt.findings)
    return core,source,r

def run(p,blocks=12,out=None,backend="package"):
    core,source,r=build_model(p,backend)
    comp=materialize(r.realization,plan(r.realization),core)
    inst=comp.edge_paths[("world","md")]["instance"]
    data=[];start=time.perf_counter()
    initial=comp.state["world"]["stores"]
    prev=np.asarray(initial["positions"]).copy()
    initial_record={"positions":prev.tolist(),"A":np.asarray(initial["A"]).tolist(),"B":np.asarray(initial["B"]).tolist(),"force":np.asarray(initial["force"]).tolist()}
    if not np.allclose(initial_record["A"],p.substrate()):raise RuntimeError("initial field lost")
    try:
        for i in range(blocks):
            comp.run(p.interval)
            s=comp.state["world"]["stores"]
            # Both processes hit the same barrier; no task-as-process semantics.
            expected=(i+1)*p.interval
            if abs(s["md_time"]-expected)>1e-8 or abs(s["chem_time"]-expected)>1e-8:
                raise RuntimeError(f"time mismatch at {i}: {s['md_time']} {s['chem_time']} expected={expected}")
            if abs(float(np.sum(s["A"]+s["B"]))-G*G)>1e-6:raise RuntimeError("mass ledger")
            if not np.array_equal(s["occupancy"],occupancy(prev)):raise RuntimeError("Jacobi snapshot occupancy mismatch")
            prev=np.asarray(s["positions"]).copy()
            data.append({"time":expected,"conversion":float(s["conversion"]),"mass_error":float(s["mass_error"]),
                "A":np.asarray(s["A"]).tolist(),"B":np.asarray(s["B"]).tolist(),"positions":np.asarray(s["positions"]).tolist(),
                "occupancy":np.asarray(s["occupancy"]).tolist(),"force":np.asarray(s["force"]).tolist()})
        result={"parameters":asdict(p),"backend":backend,"realization_id":r.realization.id,"seconds":time.perf_counter()-start,"initial":initial_record,"frames":data}
        if out:
            out=Path(out);out.mkdir(parents=True,exist_ok=True)
            for name,v in [("result",result),("build-receipt",asdict(r.receipt)),("realization",json.loads(r.realization.payload))]:
                (out/(name+".json")).write_text(json.dumps(v,indent=2,allow_nan=False))
        return result
    finally:inst.close()

if __name__=="__main__":
    r=run(Parameters(),out="evidence/probe")
    print(r["realization_id"],r["seconds"],[(f["time"],f["conversion"]) for f in r["frames"]])
