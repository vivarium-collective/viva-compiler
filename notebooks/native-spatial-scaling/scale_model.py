"""One checked spatial model, native C++ host or real Process Bigraph reference.

The numerical providers are identical for both targets. No Python callbacks in
native host. Each edge is a separately declared Process or Step.
"""
from dataclasses import dataclass,asdict
from functools import lru_cache
from pathlib import Path
from importlib.metadata import distribution,version
from hashlib import sha256
import importlib.util,os,time,json,csv,re
import numpy as np
from bigraph_schema.schema import Site
from bigraph_schema.checked import checked_tensor,checked_fill
from bigraph_schema.assembly import ReactionRule,Absent
from bigraph_schema.contract import ProcessContract
from process_bigraph import Process,Step,allocate_core
from process_bigraph.composite_spec import CompositeSpec
from process_bigraph.native import compile_host,execute
from viva_compiler import build,plan,materialize
from viva_compiler.native import Provider,compile_native,compile_native_template,abi_type
from process_bigraph.native.bridge import Kernel

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BUILD=HERE/"build"
DT=.005; BLOCK=50
PINS={"bigraph-schema":"175dda94e5e40704c2b24f640d94a3dfb9ff399a",
 "process-bigraph-base":"57421f8853ea2594cf66cdf8373608e31a98f6e2",
 "viva-compiler-base":"c0c899ba125881329e4d70d627e02386814653b7",
 "viva-lammps-base":"b7011d0419949f8499ed449ef776ef5c188b67d2",
 "spatio-flux-base":"504402cc39a35e5021b2d88ba6e7c774a066f6f6"}
def leaf(package,relative,vendor):
    local=ROOT/"vendor"/vendor/relative
    if not local.is_file():local=ROOT.parent/"native-scale"/"vendor"/vendor/relative
    p=local if local.is_file() else distribution(package).locate_file(relative)
    spec=importlib.util.spec_from_file_location(package.replace("-","_")+"_native_leaf",p)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
def providers():
    return leaf("viva-lammps","pbg_lammps/native/__init__.py","viva-lammps"),leaf("spatio-flux","spatio_flux/native/__init__.py","spatio-flux")
def compile_libraries():
    a,b=providers()
    a.build_module(BUILD/"liblammps.so");b.build_module(BUILD/"libspatio.so")
    compile_host(BUILD/"viva-host")

@dataclass(frozen=True)
class Params:
    side:int=16
    grid:int=16
    seed:int=123
    blocks:int=16
    gain:float=3.0
    diffusion:float=.08
    rate1:float=.30
    rate2:float=.38
    block:int=BLOCK
    gain2:float|None=None
    def __post_init__(self):
        if self.side<4 or self.grid<2 or self.side%2 or self.blocks<1 or self.block<1 or self.gain<0 or (self.gain2 is not None and self.gain2<0) or self.diffusion<0:raise ValueError("unsupported parameters")
    @property
    def gains(self):return (self.gain,self.gain if self.gain2 is None else self.gain2)
    @property
    def n(self):return self.side**2
    @property
    def L(self):return float(self.side)
    @property
    def interval(self):return self.block*DT
    def initial(self):
        x=np.arange(self.side)+.5;X,Y=np.meshgrid(x,x);pos=np.stack([X.ravel(),Y.ravel()],axis=1)
        types=np.random.default_rng(self.seed).permutation(np.repeat([1,2],self.n//2)).astype(np.int64)
        x=(np.arange(self.grid)+.5)*2*np.pi/self.grid;X,Y=np.meshgrid(x,x)
        a=np.exp(2*(np.cos(X-1.4)+np.cos(Y-3.1)))+.55*np.exp(3*(np.cos(X-4.5)+np.cos(Y-5.2)))
        a=.2+.8*a/a.mean()
        b=np.exp(2*(np.cos(X-4.2)+np.cos(Y-2.1)));b=.15*b/b.mean()
        fields=np.stack([a,b,np.zeros_like(a)])
        occ=occupancy(pos,types,self.grid,self.L)
        control=feedback(fields,self.gains)
        return dict(fields=fields,positions=pos,types=types,occupancy=occ,control=control,reacted=fields.copy(),md_tick=0,reaction_tick=0,diff_tick=0,conversion=0.,mass_error=0.,particle_count=self.n)

def occupancy(pos,types,g,L):
    xy=np.clip(np.floor(pos/L*g).astype(int),0,g-1)
    return np.bincount((types-1)*g*g+xy[:,1]*g+xy[:,0],minlength=2*g*g).reshape(2,g,g).astype(np.int64)
def feedback(fields,gain):
    g=fields.shape[1];x=(np.arange(g)+.5)*2*np.pi/g;X,Y=np.meshgrid(x,x)
    return np.array([v for A,gain in zip(fields[:2],([gain,gain] if np.isscalar(gain) else gain)) for v in (gain*2*np.mean(A*np.sin(X)),-gain*2*np.mean(A*np.cos(X)),gain*2*np.mean(A*np.sin(Y)),-gain*2*np.mean(A*np.cos(Y)))])

def write_assets(p,folder):
    folder=Path(folder).resolve();folder.mkdir(parents=True,exist_ok=True)
    i=p.initial();L=p.L
    data=folder/"atoms.data"
    data.write_text("Two catalyst populations\n\n"+f"{p.n} atoms\n2 atom types\n\n0 {L} xlo xhi\n0 {L} ylo yhi\n-0.5 0.5 zlo zhi\n\nMasses\n\n1 1.0\n2 1.0\n\nAtoms # atomic\n\n"+"\n".join(f"{j+1} {t} {x:.17g} {y:.17g} 0" for j,((x,y),t) in enumerate(zip(i["positions"],i["types"])))+"\n")
    script=folder/"model.in";k=2*np.pi/L
    controls=[f"c{j}" for j in range(8)]
    lines=["units lj","dimension 2","boundary p p p","atom_style atomic",f'read_data "{data}"',
      "pair_style soft 1.0","pair_coeff * * 5.0","neighbor 0.3 bin","neigh_modify every 1 delay 0 check yes",
      f"timestep {DT}",f"velocity all create 0.35 {p.seed+1} mom yes rot no dist gaussian",
      "fix integrate all nve",f"fix thermal all langevin 0.35 0.35 0.5 {p.seed+2}",
      "group catalyst1 type 1","group catalyst2 type 2"]
    lines += [f"variable {v} equal 0.0" for v in controls]
    for pop in range(2):
        j=4*pop;lines += [f"variable fx{pop} atom v_c{j}*cos({k}*x)+v_c{j+1}*sin({k}*x)",
              f"variable fy{pop} atom v_c{j+2}*cos({k}*y)+v_c{j+3}*sin({k}*y)",
              f"fix feedback{pop} catalyst{pop+1} addforce v_fx{pop} v_fy{pop} 0.0"]
    lines+=["fix planar all enforce2d","thermo 100000000","thermo_style custom step atoms temp","run 0"]
    script.write_text("\n".join(lines)+"\n")
    a,b=providers();configs={}
    configs["md"]=a.prepare_manifest(folder/"md.cfg",script,count=p.n,dt=DT,bounds=[(0,L),(0,L)],controls=controls)
    for role in ("reaction","diffusion","sense"):
        configs[role]=b.prepare_manifest(folder/(role+".cfg"),role,grid=p.grid,count=p.n,length=L,dt=DT,rates=(p.rate1,p.rate2),
          diffusion=(p.diffusion,p.diffusion*.75,p.diffusion*.6),max_dt=.1,gains=p.gains,total=float(i["fields"].sum()))
    return i,configs,(str(data),str(script))

def shape_type(dt,shape):
    element="float" if dt=="f64" else "integer"
    if not shape:return f"overwrite[{element}]"
    if dt=="i64":element="integer[64]"
    sh="|".join(map(str,shape)) if len(shape)>1 else f"({shape[0]})"
    return f"overwrite[array[{sh},{element}]]"
def face(role,g,n):
    F=("f64",(3,g,g));O=("i64",(2,g,g));P=("f64",(n,2));T=("i64",(n,));C=("f64",(8,));I=("i64",());R=("f64",())
    faces={"md":({"control":C},{"positions":P,"types":T,"tick":I}),
      "reaction":({"fields":F,"occupancy":O},{"reacted":F,"tick":I}),
      "diffusion":({"reacted":F,"reaction_tick":I},{"fields":F,"tick":I}),
      "sense":({"positions":P,"types":T,"fields":F,"md_tick":I,"diff_tick":I},{"occupancy":O,"control":C,"conversion":R,"mass_error":R,"particle_count":I})}
    ins,outs=faces[role];return {"inputs":ins,"outputs":outs}
def typed(role,g,n):return {d:{k:shape_type(*v) for k,v in f.items()} for d,f in face(role,g,n).items()}
def sem(k):
    if k.endswith("tick") or k=="tick":return {"quantity":"tick","basis":"integer_md_ticks","frame":"world"}
    if k in ("fields","reacted"):return {"quantity":"molar_equivalent_fields_ABC","basis":"reduced_equal_cell_volume","frame":"periodic_xy"}
    return {"quantity":k,"basis":"reduced_model_units","frame":"periodic_xy"}
def make_contract(role):
    return ProcessContract(summary={"md":"Resident LAMMPS motion, fixed atom IDs","reaction":"Exact first-order spatial A-to-B-to-C cascade","diffusion":"Periodic square-grid explicit finite differences","sense":"Occupancy, first-harmonic field feedback and conservation"}[role],
       coupling={d:{k:{**sem(k),"mode":"read" if d=="inputs" else "absolute"} for k in f} for d,f in face(role,2,4).items()})
class ModuleBase:
    config_schema={"grid":"integer","count":"integer","library":"string","manifest":"string","block":"integer"}
    @classmethod
    def static_face(cls,config):return typed(cls.role,config["grid"],config["count"])
    def inputs(self):return self.static_face(self.config)["inputs"]
    def outputs(self):return self.static_face(self.config)["outputs"]
    def initialize(self,config):self.kernel=None
    def ensure(self):
        if self.kernel is None:self.kernel=Kernel(self.config["library"],self.config["manifest"])
        return self.kernel
    def native_update(self,state,begin,end,epoch):
        k=self.ensure();f=face(self.role,self.config["grid"],self.config["count"])
        for v,s in f["inputs"].items():k.bind(v,state[v],s,epoch)
        k.advance(begin,end)
        return {v:k.read(v,s) for v,s in f["outputs"].items()}
    def close(self):
        if self.kernel:self.kernel.close()
class MD(ModuleBase,Process):
    role="md";contract=make_contract(role)
    def update(self,state,interval):
        k=self.ensure();return self.native_update(state,k.tick,k.tick+round(interval/DT),k.tick)
class Reaction(ModuleBase,Process):
    role="reaction";contract=make_contract(role)
    def update(self,state,interval):
        k=self.ensure();return self.native_update(state,k.tick,k.tick+round(interval/DT),k.tick)
class Diffusion(ModuleBase,Step):
    role="diffusion";contract=make_contract(role)
    def triggers(self):return {"reaction_tick":"overwrite[integer]"}
    def update(self,state):
        end=state["reaction_tick"];start=self.kernel.tick if self.kernel else 0
        if end<=start:return {}
        if end-start!=self.config["block"]:raise RuntimeError("diffusion skipped barrier")
        return self.native_update(state,start,end,end)
class Sense(ModuleBase,Step):
    role="sense";contract=make_contract(role)
    def triggers(self):return {"md_tick":"overwrite[integer]","diff_tick":"overwrite[integer]"}
    def update(self,state):
        end=state["md_tick"];start=self.kernel.tick if self.kernel else 0
        if end!=state["diff_tick"] or end<=start:return {}
        if end-start!=self.config["block"]:raise RuntimeError("sensor skipped barrier")
        return self.native_update(state,start,end,end)
CLASSES={"md":MD,"reaction":Reaction,"diffusion":Diffusion,"sense":Sense}
@lru_cache(maxsize=1)
def core_for():
    core=allocate_core(strict=True)
    for role,cls in CLASSES.items():core.register_link(cls.__name__,cls);core.register_contract(cls.__name__,cls.contract)
    return core
def compile_model(p,folder=None,*,deferred=False):
    """Build the same graph with inline defaults (legacy) or typed runtime slots."""
    core=core_for()
    if deferred:initial=None;cfg={r:"" for r in CLASSES};assets=()
    else:initial,cfg,assets=write_assets(p,folder)
    lib={r:str((BUILD/("liblammps.so" if r=="md" else "libspatio.so")).resolve()) for r in CLASSES}
    fs={r:face(r,p.grid,p.n) for r in CLASSES};types={}
    def store_name(role,d,k):return {"md":"md_tick","reaction":"reaction_tick","diffusion":"diff_tick"}[role] if d=="outputs" and k=="tick" else k
    for r,f in fs.items():
        for d,ports in f.items():
            for k,t in ports.items():types[store_name(r,d,k)]=shape_type(*t)
    stores={k:{"_type":t} if deferred else {"_type":t,"_default":initial[k].tolist() if isinstance(initial[k],np.ndarray) else initial[k]} for k,t in types.items()}
    world=checked_fill(core,checked_tensor({"stores":stores},{r:Site() for r in CLASSES}),{r:{"_type":r+"_mechanism"} for r in CLASSES})
    source=CompositeSpec(id="spatial-cascade",name="Two catalysts / three fields",state={"world":world},fidelity="real").to_document(core=core,emit=False)["state"]
    rules=[];bindings={};native={}
    for r,cls in CLASSES.items():
        role="process" if r in ("md","reaction") else "step"
        f=fs[r];config={"grid":p.grid,"count":p.n,"library":lib[r],"manifest":"@run-config" if deferred else str(cfg[r]),"block":p.block}
        edge={"_type":role,"address":{"_type":"site","_sort":cls.__name__},"config":config,
          **{d:{k:["stores",store_name(r,d,k)] for k in ports} for d,ports in f.items()}}
        if role=="process":edge["interval"]=p.interval
        rules.append(ReactionRule(redex={r:{"_type":r+"_mechanism"},r+"_edge":Absent()},reactum={r+"_edge":edge},label="elaborate "+r))
        # Each sort needs an exact face; dynamic provider config creates it.
        sort=cls.__name__+f"_{p.grid}_{p.n}"
        core.register_contract(sort,ProcessContract(summary=cls.contract.summary,face=typed(r,p.grid,p.n),coupling=cls.contract.coupling))
        edge["address"]["_sort"]=sort
        bindings["world/"+r+"_edge"]={"handler":cls.__name__}
        native["local:"+cls.__name__]=Provider(lib[r],str(cfg[r]),f["inputs"],f["outputs"],DT,assets if r=="md" else ())
    pins={**PINS,"lammps":version("lammps"),"native_provider_files":{r:sha256(Path(lib[r]).read_bytes()).hexdigest() for r in CLASSES},"config_assets":{} if deferred else {str(x):sha256(Path(x).read_bytes()).hexdigest() for x in [*cfg.values(),*assets]}}
    # Provider files, source and exact configuration are immutable in the receipt.
    start=time.perf_counter()
    result=build(source,bindings,core,rules=rules,abstract_types={r+"_mechanism" for r in CLASSES},store_semantics={("world","stores",k):sem(k) for k in stores},source_pins=pins)
    if result.realization is None:raise RuntimeError(result.receipt.findings)
    scalar=("conversion","mass_error","particle_count","md_tick","reaction_tick","diff_tick")
    snaps=("fields","positions","types","occupancy","control")
    obs={("world","stores",k):k for k in scalar};snapshots={("world","stores",k):k for k in snaps}
    if deferred:
        slots=[("world","stores",k) for k in ("fields","occupancy","control")]
        np_plan=compile_native_template(result.realization,core,native,initial_slots=slots,observables=obs,snapshots=snapshots)
    else:np_plan=compile_native(result.realization,core,native,blocks=p.blocks,observables=obs,snapshots=snapshots)
    ct=time.perf_counter()-start
    return core,result,np_plan,ct,initial

def bind_template(p,template,folder,asset_dir,*,transfer="borrow-safe",snapshots=True):
    # Reject shape/clock changes; these necessarily require a separate template.
    md=next(m for m in template.plan.modules if m.id=="world.md_edge")
    re=next(m for m in template.plan.modules if m.id=="world.reaction_edge")
    if md.outputs["positions"][1]!=(p.n,2) or re.inputs["fields"][1]!=(3,p.grid,p.grid) or template.plan.block_ticks!=p.block:
        raise ValueError("experiment changes structural face/clock")
    initial,cfg,assets=write_assets(p,folder)
    configs={"world."+r+"_edge":(str(cfg[r]),assets if r=="md" else ()) for r in CLASSES}
    values={path:initial[path[-1]] for path,_,_ in template.slots}
    plan=template.instantiate(blocks=p.blocks,configs=configs,initial_values=values,asset_dir=asset_dir,transfer=transfer)
    # Removing snapshots only changes the readout workload, not physics; retain
    # the requested output set in each execution plan and its content identity.
    if not snapshots:
        from dataclasses import replace
        plan=replace(plan,snapshots=())
    return plan,initial

def native_run(p,nplan,out):
    start=time.perf_counter();out=Path(out);traj=execute(BUILD/"viva-host",nplan,out)
    total=time.perf_counter()-start
    sec=float(re.search(r"execution_seconds=(\S+)",(out/"native.log").read_text()).group(1))
    rows=[{k:(int(v) if k in ("ticks","particle_count","md_tick","reaction_tick","diff_tick") else float(v)) for k,v in r.items()} for r in csv.DictReader(traj.open())]
    by={m.id:m for m in nplan.modules};snaps={}
    for s in nplan.snapshots:
        dt,shape=by[s.source].outputs[s.port]
        snaps[s.label]=np.fromfile(out/f"snapshot-{s.label}.bin",dtype=np.float64 if dt=="f64" else np.int64).reshape(shape)
    return rows,snaps,sec,total

def python_run(p,core,result,nplan,out,initial):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);t0=time.perf_counter()
    comp=materialize(result.realization,plan(result.realization),core)
    instances=[comp.edge_paths[("world",r+"_edge")]["instance"] for r in CLASSES]
    try:
        for m in instances:m.ensure()
        md=instances[0].kernel
        assert np.array_equal(md.read("positions",("f64",(p.n,2))),initial["positions"])
        assert np.array_equal(md.read("types",("i64",(p.n,))),initial["types"])
        setup=time.perf_counter()-t0;start=time.perf_counter();rows=[]
        labels=[o.label for o in nplan.observations]
        for i in range(p.blocks):
            comp.run(p.interval);s=comp.state["world"]["stores"];expected=(i+1)*p.block
            row={"ticks":expected,**{k:(int(s[k]) if k.endswith("tick") or k=="particle_count" else float(s[k])) for k in labels}}
            if any(row[k]!=expected for k in ("md_tick","reaction_tick","diff_tick")):raise RuntimeError("clock mismatch "+str(row))
            rows.append(row)
        snaps={o.label:np.asarray(comp.state["world"]["stores"][o.label]).copy() for o in nplan.snapshots}
        with (out/"trajectory.csv").open("w") as f:
            w=csv.DictWriter(f,fieldnames=["ticks",*labels]);w.writeheader();w.writerows(rows)
        for k,v in snaps.items():v.tofile(out/f"snapshot-{k}.bin")
        sec=time.perf_counter()-start
        return rows,snaps,sec,setup+sec
    finally:
        for m in instances:m.close()

def compare(p,out,order="native-first"):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    core,r,nplan,compile_sec,initial=compile_model(p,out/"assets")
    if order=="native-first":
        an,sn,tn,totaln=native_run(p,nplan,out/"native")
        ap,sp,tp,totalp=python_run(p,core,r,nplan,out/"python",initial)
    else:
        ap,sp,tp,totalp=python_run(p,core,r,nplan,out/"python",initial)
        an,sn,tn,totaln=native_run(p,nplan,out/"native")
    err={k:float(np.max(np.abs(sn[k]-sp[k]))) for k in sn}
    for a,b in zip(an,ap):
        assert a["ticks"]==b["ticks"] and a["particle_count"]==b["particle_count"]==p.n and abs(a["conversion"]-b["conversion"])<1e-9
        assert max(a["mass_error"],b["mass_error"])<1e-8*initial["fields"].sum()
    assert max(err.values())<1e-8,err
    (out/"build-receipt.json").write_text(json.dumps(asdict(r.receipt),indent=2))
    (out/"realization.json").write_text(r.realization.payload)
    summary={"parameters":asdict(p),"particles":p.n,"grid_cells":p.grid**2,"field_values":3*p.grid**2,"realization_id":r.realization.id,
      "order":order,"compile_seconds":compile_sec,"native_seconds":tn,"python_seconds":tp,"speedup":tp/tn,"native_total_seconds":totaln,"python_total_seconds":totalp,
       "max_array_error":err,"max_mass_error":max(x["mass_error"] for x in an),"relative_mass_error":max(x["mass_error"] for x in an)/float(initial["fields"].sum()),
       "conversion":an[-1]["conversion"],"trajectory":an}
    (out/"summary.json").write_text(json.dumps(summary,indent=2))
    np.savez_compressed(out/"fields.npz",initial_fields=initial["fields"],initial_positions=initial["positions"],initial_types=initial["types"],**sn)
    return summary
if __name__=="__main__":
    import sys
    if not (BUILD/"viva-host").is_file():compile_libraries()
    p=Params(side=int(sys.argv[1]) if len(sys.argv)>1 else 8,grid=int(sys.argv[1]) if len(sys.argv)>1 else 8,blocks=4)
    print(compare(p,HERE/"evidence/probe"),flush=True)
