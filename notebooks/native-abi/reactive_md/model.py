"""A checked bigraph model lowered into one persistent LAMMPS engine.

The Python layer has no force or reaction integrator. LAMMPS owns the particles,
neighbor lists, integration, thermostat and changing bond topology. The visible
stores are sampled observables, not a second writable molecular state.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
from functools import lru_cache
from tempfile import TemporaryDirectory
import shutil
from copy import deepcopy
from pathlib import Path
from importlib.metadata import version
import math
from hashlib import sha256
import time
import numpy as np
import yaml
from bigraph_schema.schema import Site
from bigraph_schema.assembly import ReactionRule, Absent
from bigraph_schema.checked import checked_tensor, checked_fill
from bigraph_schema.contract import ProcessContract, narrow_condition
from process_bigraph import Process, Step, allocate_core
from process_bigraph.composite_spec import CompositeSpec
from viva_compiler import build, plan, materialize

SPEC_PATH = Path(__file__).with_name("reactive_molecules.composite.yaml")
PINS = {"bigraph-schema": "175dda94e5e40704c2b24f640d94a3dfb9ff399a",
        "process-bigraph": "2fbebf2106aa5bdf5a8960dd82e20b8b5e43b106",
        "viva-compiler": "c628f3c59eabba02222e63c5ba1d1c22a26d7906"}
INTS = ("atoms", "bonds", "formed", "broken", "ticks")
FLOATS = ("temperature", "energy")
SCALARS = {**{k:"integer" for k in INTS}, **{k:"float" for k in FLOATS}}

@dataclass(frozen=True)
class Parameters:
    side: int = 6
    density: float = 0.45
    temperature: float = 0.8
    dt: float = 0.005
    block: int = 100
    seed: int = 137
    capture_radius: float = 1.35
    create_probability: float = 0.15
    break_radius: float = 1.22
    break_probability: float = 0.25
    mechanism: str = "reversible"
    reaction_stride: int = 10

    def __post_init__(self):
        for k in ("side","block","seed","reaction_stride"):
            if type(getattr(self,k)) is not int: raise ValueError(f"{k} must be an integer")
        for k in ("density","temperature","dt","capture_radius","create_probability","break_radius","break_probability"):
            v=getattr(self,k)
            if isinstance(v,bool) or not isinstance(v,(float,int)) or not math.isfinite(v):
                raise ValueError(f"{k} must be finite")
        if not 3<=self.side<=40 or not 0.1<=self.density<=0.8 or not 0.05<=self.temperature<=3: raise ValueError("invalid lattice or thermodynamic conditions")
        if not 0<self.dt<=0.01 or not 1<=self.reaction_stride<=self.block or self.block%self.reaction_stride: raise ValueError("invalid timestep/grid")
        if not 0<self.capture_radius<=1.5 or not 1.0<=self.break_radius<1.5: raise ValueError("invalid reaction distance")
        if not all(0<=v<=1 for v in (self.create_probability,self.break_probability)): raise ValueError("reaction probabilities outside [0,1]")
        if self.mechanism not in ("reversible","irreversible","disabled"): raise ValueError("unknown mechanism")
        if not 1<=self.seed<100000000: raise ValueError("invalid seed")
    @property
    def n(self):return self.side**3
    @property
    def length(self): return (self.n/self.density)**(1/3)
    @property
    def interval(self):return round(self.dt*self.block,9)
    def positions(self):
        x=(np.arange(self.side)+0.5)*self.length/self.side
        return np.stack(np.meshgrid(x,x,x,indexing="ij"),axis=-1).reshape(-1,3)
    def species(self):
        a=np.ones(self.n,dtype=int); a[self.n//2:]=2
        np.random.default_rng(self.seed).shuffle(a)
        return a

def write_native_input(p:Parameters, directory:Path):
    """Lower model parameters to an ordinary LAMMPS input and topology templates.
    This is pure model preparation: no simulator is instantiated. All outputs
    can be consumed by both LAMMPSProcess and the native ABI module.
    """
    directory=Path(directory).resolve()
    directory.mkdir(parents=True,exist_ok=True)
    if any(c in str(directory) for c in ('"', '\n')): raise ValueError("unsafe directory")
    for f in Path(__file__).with_name("templates").iterdir():
        shutil.copyfile(f,directory/f.name)
    L=p.length
    data=directory/"initial.data"
    lines=["Reactive A/B lattice", "",f"{p.n} atoms","0 bonds","4 atom types","1 bond types","",
           f"0 {L:.17g} xlo xhi",f"0 {L:.17g} ylo yhi",f"0 {L:.17g} zlo zhi",
           "", "Masses","","1 1.0","2 1.0","3 1.0","4 1.0","","Atoms # bond",""]
    lines += [f"{i+1} 0 {int(t)} {x:.17g} {y:.17g} {z:.17g}" for i,(t,(x,y,z)) in enumerate(zip(p.species(),p.positions()))]
    data.write_text("\n".join(lines)+"\n")
    cmds=["units lj", "dimension 3","boundary p p p","atom_style bond",
          f'read_data "{data}" extra/bond/per/atom 2 extra/special/per/atom 4',
          "pair_style soft 1.5","pair_coeff * * 4.0","bond_style harmonic","bond_coeff 1 12.0 1.0",
          "special_bonds lj 1 1 1","neighbor 0.35 bin","neigh_modify every 1 delay 0 check yes",
          "comm_modify cutoff 3.0",f"timestep {p.dt:.17g}",
          f"velocity all create {p.temperature} {p.seed+1} mom yes rot no dist gaussian",
          "fix integrate all nve",f"fix thermal all langevin {p.temperature} {p.temperature} 1.0 {p.seed+2} zero yes",
          "thermo 100000000","thermo_style custom step atoms bonds temp pe ke","thermo_modify norm no"]
    if p.mechanism!="disabled" and p.create_probability:
        cmds += [f'molecule free "{directory/"unbound.mol"}"',f'molecule bound "{directory/"bound.mol"}"']
        rxn=f'fix reaction all bond/react react bind all {p.reaction_stride} 0 {p.capture_radius} free bound "{directory/"ab.map"}" prob {p.create_probability} {p.seed+3}'
        if p.mechanism=="reversible" and p.break_probability:
            rxn+=f' react unbind all {p.reaction_stride} {p.break_radius} 1.5 bound free "{directory/"ab.map"}" prob {p.break_probability} {p.seed+4}'
        cmds.append(rxn)
    cmds.append("run 0")
    path=directory/"model.in"
    path.write_text("\n".join(cmds)+"\n")
    return path

class LammpsKernel:
    """In-process C++ LAMMPS with resident state and native reaction fixes."""
    def __init__(self,p:Parameters):
        from lammps import lammps
        self.p=p
        self.engine=lammps(cmdargs=["-log","none","-screen","none","-nocite"])
        self.closed=False
        try:
            self._setup()
        except Exception:
            self.close()
            raise

    def _setup(self):
        p=self.p
        self.tempdir=TemporaryDirectory(prefix="reactive-md-")
        path=write_native_input(p,Path(self.tempdir.name))
        self.engine.file(str(path))
        self.ticks=0
        self.has_create=p.mechanism!="disabled" and p.create_probability>0
        self.has_break=p.mechanism=="reversible" and p.break_probability>0 and self.has_create
        if int(self.engine.get_natoms()) != p.n: raise RuntimeError("initial particle count mismatch")

    def close(self):
        if not self.closed:
            self.engine.close();self.closed=True
            if hasattr(self,"tempdir"): self.tempdir.cleanup()

    def counters(self):
        l=self.engine
        # fix bond/react exposes cumulative reaction counts in rule order.
        def cumulative(name,exists):
            return int(round(l.extract_fix("reaction",0,1,0 if name=="associate" else 1))) if exists else 0
        return {"atoms":int(l.get_natoms()),"bonds":int(round(l.get_thermo("bonds"))),
                "formed":cumulative("associate",self.has_create),"broken":cumulative("dissociate",self.has_break),
                "ticks":self.ticks,"temperature":float(l.get_thermo("temp")),
                "energy":float(l.get_thermo("pe")+l.get_thermo("ke"))}

    def advance(self, *, snapshots=True):
        # Preserve native state and RNG between calls, ask LAMMPS for a batch.
        self.engine.command(f"run {self.p.block} pre no post no")
        self.ticks+=self.p.block
        result=self.counters()
        if snapshots:
            result["positions"]=np.ctypeslib.as_array(self.engine.gather_atoms("x",1,3)).reshape(self.p.n,3).copy()
        return result

    def topology(self):
        # API returns triples (bond type, id1, id2).
        n,data=self.engine.gather_bonds()
        return np.ctypeslib.as_array(data,shape=(int(n)*3,)).reshape(-1,3).copy() if n else np.empty((0,3),int)

def ports(n):
    return {**{k:f"overwrite[{v}]" for k,v in SCALARS.items()},"positions":f"overwrite[array[{n}|3,float]]"}

def md_coupling():
    return {"outputs":{k:{"quantity":k,"basis":"reduced_LJ","frame":"periodic_box","mode":"absolute"} for k in (*SCALARS,"positions")}}

def generic_contract():
    c=ProcessContract(summary="Resident LAMMPS mechanics and stochastic template reactions; absolute observation face",
       assumptions=["Uniform particle mass; atom counts conserved; thermostat and topology changes exchange energy; not an atomistic force field"],
       coupling=md_coupling())
    c=narrow_condition(c,"post","outputs.bonds == outputs.formed - outputs.broken",name="reaction_ledger")
    c=narrow_condition(c,"post","2 * outputs.bonds <= outputs.atoms",name="monovalent_capacity")
    return c

class LammpsReactiveMD(Process):
    config_schema={k:{"_type":"integer" if type(v) is int else "float" if type(v) is float else "string","_default":v}
                   for k,v in asdict(Parameters()).items()}
    contract=generic_contract()
    @classmethod
    def static_face(cls,config):
        p=Parameters(**{**asdict(Parameters()),**config})
        return {"inputs":{},"outputs":ports(p.n)}
    def inputs(self):return {}
    def outputs(self):return self.static_face(self.config)["outputs"]
    def initialize(self, config):self.kernel=None
    def update(self,state,interval):
        if self.kernel is None:self.kernel=LammpsKernel(Parameters(**self.config))
        p=self.kernel.p
        if not math.isclose(interval,p.interval,rel_tol=0,abs_tol=1e-8):raise RuntimeError("wrong macro timestep")
        result=self.kernel.advance()
        if result["atoms"]!=p.n or result["bonds"]!=result["formed"]-result["broken"]:raise RuntimeError("native ledger failed")
        if not 0<=result["bonds"]<=p.n//2 or not np.isfinite(result["positions"]).all():raise RuntimeError("invalid molecular state")
        return result
    def close(self):
        if getattr(self,"kernel",None):self.kernel.close()

class ReactionLedger(Step):
    _ins={k:f"overwrite[{SCALARS[k]}]" for k in INTS}
    _outs={"bound_fraction":"overwrite[float]"}
    contract=ProcessContract(summary="Verify stoichiometric count and measure fraction of bound particles",
        face={"inputs":_ins,"outputs":_outs},
        coupling={"inputs":{k:{"quantity":k,"basis":"reduced_LJ","frame":"periodic_box","mode":"read"} for k in INTS},
                  "outputs":{"bound_fraction":{"quantity":"bound_fraction","basis":"fraction","frame":"periodic_box","mode":"absolute"}}})
    contract=narrow_condition(contract,"post","outputs.bound_fraction <= 1",name="fraction_upper")
    def inputs(self):return self._ins
    def outputs(self):return self._outs
    def triggers(self):return {"ticks":self._ins["ticks"]}
    def update(self,state):
        if state["atoms"]<=0 or state["bonds"]!=state["formed"]-state["broken"]:raise RuntimeError("reaction ledger failed")
        return {"bound_fraction":2*state["bonds"]/state["atoms"]}

def make_core(p):
    return _core_for_n(p.n)

@lru_cache(maxsize=8)
def _core_for_n(n):
    c=allocate_core(strict=True)
    c.register_link("LammpsReactiveMD",LammpsReactiveMD)
    c.register_link("ReactionLedger",ReactionLedger)
    face={"inputs":{},"outputs":ports(n)}
    c.register_contract(f"ReactiveMDContract_{n}",ProcessContract(summary="Coupled mechanics and topology change",face=face,coupling=md_coupling()))
    return c

def assemble(core,p):
    obs={k:{"_type":f"overwrite[{t}]","_default":p.n if k=="atoms" else 0 if k in INTS else 0.0} for k,t in SCALARS.items()}
    obs["positions"]={"_type":f"overwrite[array[{p.n}|3,float]]"}
    obs["bound_fraction"]={"_type":"overwrite[float]","_default":0.0}
    ledger={"_type":"step","address":"local:ReactionLedger","config":{},
        "inputs":{k:["observables",k] for k in INTS},"outputs":{"bound_fraction":["observables","bound_fraction"]}}
    open_world=checked_tensor({"observables":obs,"ledger":ledger},{"mechanics":Site(),"reactions":Site()})
    world=checked_fill(core,open_world,{"mechanics":{"_type":"molecular_motion","integrator":"velocity_verlet","thermostat":"langevin"},
        "reactions":{"_type":"contact_reaction","reaction":p.mechanism,"capture_radius":p.capture_radius,"break_radius":p.break_radius}})
    return {"world":world}

def fusion_rule(p):
    wiring={k:["observables",k] for k in ports(p.n)}
    fused={"_type":"process","address":{"_type":"site","_sort":f"ReactiveMDContract_{p.n}"},
           "interval":p.interval,"config":asdict(p),"inputs":{},"outputs":wiring}
    return ReactionRule(redex={"mechanics":{"_type":"molecular_motion"},"reactions":{"_type":"contact_reaction"},"engine":Absent()},
                        reactum={"engine":fused},label="fuse compatible molecular motion and contact reaction into resident LAMMPS")

def build_model(p):
    core=make_core(p)
    source=assemble(core,p)
    semantics={("world","observables",k):{a:b for a,b in v.items() if a!="mode"} for k,v in md_coupling()["outputs"].items()}
    semantics[("world","observables","bound_fraction")]={"quantity":"bound_fraction","basis":"fraction","frame":"periodic_box"}
    result=build(source,{"world/engine":{"handler":"LammpsReactiveMD"}},core,
                 rules=[fusion_rule(p)],abstract_types={"molecular_motion","contact_reaction"},
                 store_semantics=semantics,source_pins={**PINS,"lammps":version("lammps"), **{x.name:sha256(x.read_bytes()).hexdigest() for x in sorted(Path(__file__).with_name("templates").glob("*"))}})
    if not result.realization:raise RuntimeError(result.receipt.findings)
    return core,source,result

def build_document(core=None,**overrides):
    """CompositeSpec generator; normal Vivarium front doors receive native doc.
    Compiler is run first, not bypassed. Use run_model for enforced execution.
    """
    p=Parameters(**overrides)
    native,_,r=build_model(p)
    if core is not None:
        core.register_link("LammpsReactiveMD",LammpsReactiveMD);core.register_link("ReactionLedger",ReactionLedger)
    return {"state":r.realization.document,"global_time_precision":9}

def read_spec():
    return CompositeSpec.from_file(SPEC_PATH)

def run_model(p,blocks=50,*,scheduler="heap",keep_positions=True):
    c,source,b=build_model(p)
    comp=materialize(b.realization,plan(b.realization,scheduler=scheduler),c)
    rows=[]; positions=[]; topology=[]; start=time.perf_counter()
    inst=comp.edge_paths[("world","engine")]["instance"]
    try:
        for i in range(blocks):
            comp.run(p.interval)
            o=comp.state["world"]["observables"]
            rows.append({"time":float(comp.state["global_time"]),**{k:float(o[k]) if k in FLOATS else int(o[k]) for k in SCALARS},"bound_fraction":float(o["bound_fraction"])})
            if keep_positions:
                positions.append(np.asarray(o["positions"]).copy())
                bonds=inst.kernel.topology()
                pairs=bonds[:,1:]-1
                assert len(bonds)==rows[-1]["bonds"]
                assert len(np.unique(pairs))==2*len(pairs)
                assert np.all(p.species()[pairs[:,0]] != p.species()[pairs[:,1]])
                topology.append(bonds)
        elapsed=time.perf_counter()-start
        enforcer=comp._contract_enforcer
        return {"params":asdict(p),"realization_id":b.realization.id,"receipt":asdict(b.receipt),"realization":b.realization.metadata,
                "source":source,"rows":rows,"positions":positions,"topology":topology,"species":p.species(),"seconds":elapsed,
                "contract_checks":enforcer.checked,"contract_skipped":enforcer.skipped,"contract_violations":enforcer.violations}
    finally:
        inst.close()
