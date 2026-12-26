"""Lower audited process-bigraph realizations to the common-barrier native ABI.

The native face is checked against the same schema/coupling as the Python target.
Unsupported graph semantics fail closed; this is not a general replacement for
Composite's DEVS scheduler, dynamic topology, or reducers.
"""
from dataclasses import dataclass, asdict, replace
from pathlib import Path
from process_bigraph.native.plan import file_digest
from process_bigraph.native import write_initial_file
from math import isclose
import numpy as np
from bigraph_schema.checked import document_digest
from bigraph_schema.schema import Overwrite, Array, Float, Integer
from process_bigraph.document_audit import audit_document, iter_edge_nodes, at_path
from process_bigraph.native import Module, Wire, Observation, Initial, Snapshot, NativePlan
from viva_compiler.compiler import CompileError
from viva_compiler.checked import _provider_fingerprints, plan as plan_of, materialize

@dataclass(frozen=True)
class Provider:
    library: str
    config: str
    inputs: dict
    outputs: dict
    # Native physics tick expressed in the model's time unit.
    dt: float
    assets: tuple = ()

def abi_type(core,s):
    x=core.access(s)
    if not isinstance(x,Overwrite):raise CompileError("native pilot requires absolute (overwrite) stores")
    x=x._value
    if getattr(x,"_units",""):raise CompileError("unit-bearing native conversion not supported")
    if isinstance(x,Integer):return ("i64",())
    if isinstance(x,Float):return ("f64",())
    if isinstance(x,Array) and str(x._data) in ("float64","int64"):return ("f64" if str(x._data)=="float64" else "i64",tuple(x._shape))
    raise CompileError(f"unsupported native ABI face: {s}")

def compile_native(realization,core,providers,*,blocks,observables,snapshots=None):
    return _compile_native(realization,core,providers,blocks=blocks,observables=observables,snapshots=snapshots)

def _compile_native(realization,core,providers,*,blocks,observables,snapshots=None,deferred=None):
    slots={}

    md=realization.metadata
    if document_digest(md)!=realization.id:raise CompileError("realization integrity")
    state=md["state"]
    if md["providers"] != _provider_fingerprints(core,state):raise CompileError("provider changed after realization")
    audit=audit_document(core,state,require_contract=True,store_semantics={tuple(k):v for k,v in md["store_semantics"]})
    if not audit.ok:raise CompileError(f"native re-audit failed: {audit.findings}")
    modules=[]; ids={}; writer={}; consumers=[]; block_ticks=None; base_dt=None
    for path,node in iter_edge_nodes(state):
        address=node["address"]
        if address not in providers:raise CompileError(f"missing native provider: {address}")
        p=providers[address]; sig=audit.signatures[path]
        iface={d:{k:abi_type(core,v) for k,v in sig.face[d].items()} for d in ("inputs","outputs")}
        if iface["inputs"]!=p.inputs or iface["outputs"]!=p.outputs:raise CompileError(f"native provider face mismatch: {path}")
        module_id=".".join(path);ids[path]=module_id
        if sig.kind=="process":
            if p.dt<=0:raise CompileError("native timestep must be positive")
            # interval is optional in the audited document (defaults to 1.0); read
            # it the same way so an omitted interval fails closed, not with KeyError.
            ratio=node.get("interval",1.0)/p.dt
            if not isclose(ratio,round(ratio),rel_tol=0,abs_tol=1e-9) or round(ratio)<1:raise CompileError("noninteger native block")
            if block_ticks is not None and (block_ticks!=round(ratio) or not isclose(base_dt,p.dt)):raise CompileError("mixed-clock plan not supported")
            block_ticks,base_dt=round(ratio),p.dt
        modules.append(Module(module_id,sig.kind,p.library,p.config,p.inputs,p.outputs,p.assets))
    for r in audit.rows:
        key=tuple(r["store"]); edge=ids[tuple(r["edge"])]; port=r["port"]
        if r["direction"]=="outputs":
            if key in writer:raise CompileError("multiple native writers")
            writer[key]=(edge,port)
        else:consumers.append((key,edge,port))
    wires=[];initials={};by_id={m.id:m for m in modules}
    cascade={}  # lazily-materialized post-init-cascade state, for step-sourced gen-0
    def gen_zero(key,source,declaration):
        # The gen-0 value a process reads on its first `previous` input is the store
        # AFTER the zero-time step cascade. A Step writer runs at composite init, so
        # its store's gen-0 is the step's output, NOT the raw _default; seeding from
        # _default would diverge from the authoritative Python executor (ADR-A1). A
        # Process writer does not advance at t=0, so its store's gen-0 IS _default --
        # use it directly and skip materialization. Compute the cascade state once,
        # only when a step actually sources a `previous` wire.
        if by_id[source].role!="step":
            return declaration["_default"]
        if "state" not in cascade:
            try:
                comp=materialize(realization,plan_of(realization),core)
                comp.run(0.0)  # settle reactive steps; processes do not advance at t=0
            except Exception as e:
                raise CompileError(f"cannot compute generation-zero step cascade: {e}") from e
            cascade["state"]=comp.state
        node=cascade["state"]
        for k in key:node=node[k]
        return node
    for key,edge,port in consumers:
        if key not in writer:raise CompileError("native external or unbound store input")
        source,output=writer[key]
        epoch="previous" if by_id[edge].role=="process" else "current"
        if epoch=="previous":
            declaration=at_path(state,key)
            if deferred is not None:
                if key not in deferred or "_default" in declaration:raise CompileError(f"expected declared deferred initial slot without inline default {key}")
                slots[key]=(source,output)
                wires.append(Wire(source,output,edge,port,epoch))
                continue
            if "_default" not in declaration:raise CompileError(f"missing explicit generation-zero snapshot {key}")
            dtype,shape=by_id[source].outputs[output]
            value=np.asarray(gen_zero(key,source,declaration))
            if value.shape!=shape or value.dtype.kind not in ("iuf" if dtype=="f64" else "iu"):
                raise CompileError(f"invalid initial snapshot {key}")
            if not np.isfinite(value).all():raise CompileError("nonfinite native initial")
            vals=tuple((float if dtype=="f64" else int)(v) for v in value.reshape(-1))
            initials[(source,output)]=Initial(source,output,vals)
        wires.append(Wire(source,output,edge,port,epoch))
    obs=[]
    # Sort by path so an identical set of observations registered in a different
    # caller-dict order lowers to the same plan (stable content address).
    for path,label in sorted(observables.items()):
        if tuple(path) not in writer:raise CompileError(f"unwired observation {path}")
        source,port=writer[tuple(path)]
        obs.append(Observation(label,source,port))
    if block_ticks is None:raise CompileError("no native process")
    snaps=[]
    for path,label in sorted((snapshots or {}).items()):
        if tuple(path) not in writer:raise CompileError(f"unwired snapshot {path}")
        source,port=writer[tuple(path)];snaps.append(Snapshot(label,source,port))
    plan=NativePlan(realization.id,block_ticks,blocks,tuple(modules),tuple(wires),tuple(obs),tuple(initials.values()),tuple(snaps))
    plan.validated_order(template=deferred is not None)
    if deferred is not None:
        if set(slots)!=deferred:raise CompileError("unused initial slot")
        return plan,slots
    return plan


@dataclass(frozen=True)
class NativeTemplate:
    """Content-addressed static realization plus typed late-bound initial/config slots.

    Python is not in the run loop. This template is not itself executable;
    instantiation must satisfy *every* slot before a NativePlan is produced.
    Provider library and ABI face are immutable, configs are trusted run inputs.
    """
    id: str
    plan: NativePlan
    slots: tuple
    libraries: tuple

    def _payload(self):
        return {"plan":asdict(self.plan),"slots":self.slots,"libraries":self.libraries}

    def instantiate(self, *, blocks, configs, initial_values, asset_dir, transfer="borrow-safe"):
        if document_digest(self._payload())!=self.id:raise CompileError("native template integrity")
        if set(configs)!={m.id for m in self.plan.modules}:raise CompileError("missing or extra module config slots")
        if set(initial_values)!={path for path,_,_ in self.slots}:raise CompileError("missing or extra initial slots")
        for library,digest in self.libraries:
            if file_digest(library)!=digest:raise CompileError("native provider binary changed")
        modules=[]
        for m in self.plan.modules:
            config,assets=configs[m.id]
            # Config paths and their declared assets are runtime values; native
            # API shape and clock checks remain authoritative in the host.
            modules.append(replace(m,config=str(config),assets=tuple(map(str,assets))))
        by_id={m.id:m for m in self.plan.modules}
        initials=[]
        for path,source,port in self.slots:
            # A wrong-shape/dtype slot value is rejected by write_initial_file as a
            # ValueError; surface it as CompileError like every other native-lowering
            # rejection (ADR-A1), not as a bare ValueError.
            try:
                initials.append(write_initial_file(source,port,by_id[source].outputs[port],initial_values[path],asset_dir))
            except ValueError as e:
                raise CompileError(f"invalid initial slot {path}: {e}") from e
        initials=tuple(initials)
        plan=replace(self.plan,blocks=blocks,modules=tuple(modules),initials=initials,transfer=transfer,template_id=self.id)
        plan.validated_order()
        return plan

def compile_native_template(realization,core,providers,*,initial_slots,observables,snapshots=None):
    """Compile once per structural graph/clock/ABI face, binding run data later.

    Only explicitly declared generation-zero store slots may omit inline
    defaults; extra/missing slots fail closed. No modification to ordinary
    checked build or Python materialization semantics is required.
    """
    if any(p.config or p.assets for p in providers.values()):
        raise CompileError("template providers require deferred config and asset slots")
    deferred={tuple(path) for path in initial_slots}
    plan,slots=_compile_native(realization,core,providers,blocks=1,observables=observables,snapshots=snapshots,deferred=deferred)
    libs=tuple(sorted((p,file_digest(p)) for p in {m.library for m in plan.modules}))
    value=NativeTemplate("",plan,tuple((k,*slots[k]) for k in sorted(slots)),libs)
    return replace(value,id=document_digest(value._payload()))
