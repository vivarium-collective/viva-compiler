"""Lower audited process-bigraph realizations to the common-barrier native ABI.

The native face is checked against the same schema/coupling as the Python target.
Unsupported graph semantics fail closed; this is not a general replacement for
Composite's DEVS scheduler, dynamic topology, or reducers.
"""
from dataclasses import dataclass
from math import isclose
import numpy as np
from bigraph_schema.checked import document_digest
from bigraph_schema.schema import Overwrite, Array, Float, Integer
from process_bigraph.document_audit import audit_document, iter_edge_nodes, at_path
from process_bigraph.native import Module, Wire, Observation, Initial, Snapshot, NativePlan
from viva_compiler.compiler import CompileError
from viva_compiler.checked import _provider_fingerprints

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
            ratio=node["interval"]/p.dt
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
    for key,edge,port in consumers:
        if key not in writer:raise CompileError("native external or unbound store input")
        source,output=writer[key]
        epoch="previous" if by_id[edge].role=="process" else "current"
        if epoch=="previous":
            declaration=at_path(state,key)
            if "_default" not in declaration:raise CompileError(f"missing explicit generation-zero snapshot {key}")
            dtype,shape=by_id[source].outputs[output]
            value=np.asarray(declaration["_default"])
            if value.shape!=shape or value.dtype.kind not in ("iuf" if dtype=="f64" else "iu"):
                raise CompileError(f"invalid initial snapshot {key}")
            if not np.isfinite(value).all():raise CompileError("nonfinite native initial")
            vals=tuple((float if dtype=="f64" else int)(v) for v in value.reshape(-1))
            initials[(source,output)]=Initial(source,output,vals)
        wires.append(Wire(source,output,edge,port,epoch))
    obs=[]
    for path,label in observables.items():
        if tuple(path) not in writer:raise CompileError(f"unwired observation {path}")
        source,port=writer[tuple(path)]
        obs.append(Observation(label,source,port))
    if block_ticks is None:raise CompileError("no native process")
    snaps=[]
    for path,label in (snapshots or {}).items():
        if tuple(path) not in writer:raise CompileError(f"unwired snapshot {path}")
        source,port=writer[tuple(path)];snaps.append(Snapshot(label,source,port))
    plan=NativePlan(realization.id,block_ticks,blocks,tuple(modules),tuple(wires),tuple(obs),tuple(initials.values()),tuple(snaps))
    plan.validated_order()
    return plan
