from copy import deepcopy
import pytest
from process_bigraph import Process, DraftProcess, draft_process, allocate_core
from bigraph_schema.contract import ProcessContract
from viva_compiler import build,plan,materialize,Compiler,CompileError
from process_bigraph.document_audit import wiring_interface

@draft_process(name="Signal", inputs={"x":"float"}, outputs={"y":"float"},contract={"summary":"test"})
class Signal(DraftProcess): pass

@draft_process(name="Signal2",inputs={"x":"float"},outputs={"y":"float"},contract={"summary":"test"})
class Signal2(DraftProcess): pass

class Handler(Process):
    contract=ProcessContract(face={"inputs":{"x":"float"},"outputs":{"y":"float"}})
    def inputs(self): return {"x":"float"}
    def outputs(self): return {"y":"float"}
    def update(self,state,interval): return {"y":2*state["x"]*interval}
class Extra(Handler):
    contract=None
    def outputs(self):return {"y":"float","z":"float"}
class Broken(Handler):
    contract=None
    def inputs(self):return self.config["oops"]

@pytest.fixture
def core():
    c=allocate_core(strict=True)
    for cls in (Signal,Signal2,Handler,Extra,Broken):c.register_link(cls.__name__,cls)
    return c

def model():
    return {"cell":{"x":{"_type":"float","_default":1.0},"y":{"_type":"float","_default":0.0},
                    "p":{"_type":"process","address":"local:Signal","inputs":{"x":["x"]},"outputs":{"y":["y"]}}}}
def env():return {"Signal":{"handler":"Handler"}}

def test_binding_and_materialization(core):
    src=model(); r=build(src,env(),core)
    assert r.receipt.status=="realized",r.receipt.findings
    assert src["cell"]["p"]["address"]=="local:Signal"
    assert wiring_interface(src)==wiring_interface(r.realization.document)
    assert build(src,env(),core).realization.id==r.realization.id
    d=r.realization.document; d["cell"]["x"]["_default"]=100.
    assert r.realization.document["cell"]["x"]["_default"]==1.
    comp=materialize(r.realization,plan(r.realization),core);comp.run(3)
    assert comp.state["cell"]["y"]==6.

@pytest.mark.parametrize("handler,code",[("Extra","PORT_SET_MISMATCH"),("Broken","SIGNATURE_UNRESOLVED"),("Unknown","UNKNOWN_HANDLER")])
def test_block_invalid_handler(core,handler,code):
    r=build(model(),{"Signal":{"handler":handler}},core)
    assert r.realization is None and code in str(r.receipt.findings)

def test_missing_draft(core):
    r=build(model(),{},core)
    assert r.realization is None and "UNBOUND_DRAFT" in str(r.receipt.findings)

def test_override_is_scoped(core):
    e=env();e["Signal"]["init"]={"cell/x":3.}
    r=build(model(),e,core)
    assert r.realization.document["cell"]["x"]["_default"]==3.
    e["Signal"]["init"]={"missing":3.}
    assert build(model(),e,core).realization is None

def test_conflict(core):
    d=model();d["cell"]["q"]=deepcopy(d["cell"]["p"]);d["cell"]["q"]["address"]="local:Signal2"
    e=env();e["Signal"]["init"]={"cell/x":2.}
    e["Signal2"]={"handler":"Handler","init":{"cell/x":3.}}
    r=build(d,e,core)
    assert r.realization is None and "CONFLICTING_OVERRIDE" in str(r.receipt.findings)

def test_legacy_api_kept(core):
    checked,trace=Compiler(core).compile_checked(model(),env())
    assert checked["cell"]["p"]["address"]=="local:Handler" and len(trace)==1


def test_contract_sorted_address_hole(core):
    d=model()
    core.register_contract("SignalFace",Handler.contract)
    d["cell"]["p"]["address"]={"_type":"site","_sort":"SignalFace"}
    r=build(d,{"cell/p":{"handler":"Handler"}},core)
    assert r.realization, r.receipt.findings
    assert r.receipt.trace[-1]["signature"]=="site:cell/p"
    assert build(d,{},core).realization is None

def test_compile_feedback_initial_snapshot(core,tmp_path):
    from viva_compiler.native import Provider,compile_native
    class Loop(Process):
        contract=ProcessContract(face={"inputs":{"x":"overwrite[float]"},"outputs":{"y":"overwrite[float]"}})
        def inputs(self):return {"x":"overwrite[float]"}
        def outputs(self):return {"y":"overwrite[float]"}
        def update(self,state,interval):return {"y":state["x"]}
    core.register_link("Loop",Loop)
    # Provider fingerprint needs source file. No native load during compilation.
    d={"x":{"_type":"overwrite[float]","_default":3.0},
       "p":{"_type":"process","interval":1.,"address":"local:Loop","inputs":{"x":["x"]},"outputs":{"y":["x"]}}}
    r=build(d,{},core);assert r.realization,r.receipt.findings
    lib=tmp_path/"mock.so";lib.touch()
    p=Provider(str(lib),"",{"x":("f64",())},{"y":("f64",())},.1)
    plan=compile_native(r.realization,core,{"local:Loop":p},blocks=2,observables={("x",):"x"},snapshots={("x",):"x"})
    assert plan.wires[0].epoch=="previous" and plan.initials[0].values==(3.0,)
    assert plan.block_ticks==10 and plan.snapshots[0].label=="x"
    del d["x"]["_default"]
    r=build(d,{},core);assert r.realization
    with pytest.raises(CompileError,match="missing explicit generation-zero"):
        compile_native(r.realization,core,{"local:Loop":p},blocks=2,observables={})

def test_reusable_native_template(core,tmp_path):
    from viva_compiler.native import Provider,compile_native_template
    import numpy as np
    class LoopTemplate(Process):
        contract=ProcessContract(face={"inputs":{"x":"overwrite[float]"},"outputs":{"y":"overwrite[float]"}})
        def inputs(self):return self.contract.face["inputs"]
        def outputs(self):return self.contract.face["outputs"]
        def update(self,state,interval):return {"y":state["x"]}
    core.register_link("LoopTemplate",LoopTemplate)
    d={"x":{"_type":"overwrite[float]"},
       "p":{"_type":"process","interval":1.,"address":"local:LoopTemplate","inputs":{"x":["x"]},"outputs":{"y":["x"]}}}
    r=build(d,{},core);assert r.realization,r.receipt.findings
    lib=tmp_path/"mock.so";lib.touch()
    providers={"local:LoopTemplate":Provider(str(lib),"",{"x":("f64",())},{"y":("f64",())},.1)}
    with pytest.raises(CompileError,match="deferred initial slot"):
        compile_native_template(r.realization,core,providers,initial_slots=[],observables={})
    t=compile_native_template(r.realization,core,providers,initial_slots=[("x",)],observables={("x",):"x"})
    args=dict(blocks=2,configs={"p":("",())},asset_dir=tmp_path/"assets")
    a=t.instantiate(**args,initial_values={("x",):3.0})
    b=t.instantiate(**args,initial_values={("x",):4.0})
    assert a.template_id==b.template_id==t.id and a.initials[0].sha256!=b.initials[0].sha256
    assert a.receipt()["plan_id"]!=b.receipt()["plan_id"]
    with pytest.raises(CompileError,match="missing or extra initial"):
        t.instantiate(**args,initial_values={})
    # A nonfinite or wrong-shape slot value is a native-lowering rejection, so it
    # surfaces as CompileError (ADR-A1), not a bare ValueError from write_initial_file.
    with pytest.raises(CompileError,match="nonfinite"):
        t.instantiate(**args,initial_values={("x",):np.nan})
    with pytest.raises(CompileError,match="invalid initial slot"):
        t.instantiate(**args,initial_values={("x",):np.array([1.,2.])})  # wrong shape for a scalar slot
    lib.write_bytes(b"changed")
    with pytest.raises(CompileError,match="binary changed"):
        t.instantiate(**args,initial_values={("x",):1.})


def _loop(core):
    class Loop(Process):
        contract=ProcessContract(face={"inputs":{"x":"overwrite[float]"},"outputs":{"y":"overwrite[float]"}})
        def inputs(self):return {"x":"overwrite[float]"}
        def outputs(self):return {"y":"overwrite[float]"}
        def update(self,state,interval):return {"y":state["x"]}
    core.register_link("Loop",Loop)

def test_compile_omitted_interval_defaults_not_keyerror(core,tmp_path):
    """A process node without an explicit interval defaults to 1.0 (as the audit
    does) and lowers, rather than raising a bare KeyError."""
    from viva_compiler.native import Provider,compile_native
    _loop(core)
    d={"x":{"_type":"overwrite[float]","_default":3.0},
       "p":{"_type":"process","address":"local:Loop","inputs":{"x":["x"]},"outputs":{"y":["x"]}}}  # no interval
    r=build(d,{},core);assert r.realization,r.receipt.findings
    lib=tmp_path/"mock.so";lib.touch()
    p=Provider(str(lib),"",{"x":("f64",())},{"y":("f64",())},.1)
    plan=compile_native(r.realization,core,{"local:Loop":p},blocks=2,
                        observables={("x",):"x"},snapshots={("x",):"x"})
    assert plan.block_ticks==10  # default interval 1.0 / dt 0.1

def test_observation_order_is_canonical(core,tmp_path):
    """The same observations registered in a different caller-dict order lower to
    the same plan (stable content address)."""
    from viva_compiler.native import Provider,compile_native
    _loop(core)
    d={"x1":{"_type":"overwrite[float]","_default":3.0},
       "x2":{"_type":"overwrite[float]","_default":5.0},
       "p1":{"_type":"process","interval":1.,"address":"local:Loop","inputs":{"x":["x1"]},"outputs":{"y":["x1"]}},
       "p2":{"_type":"process","interval":1.,"address":"local:Loop","inputs":{"x":["x2"]},"outputs":{"y":["x2"]}}}
    r=build(d,{},core);assert r.realization,r.receipt.findings
    lib=tmp_path/"mock.so";lib.touch()
    p=Provider(str(lib),"",{"x":("f64",())},{"y":("f64",())},.1)
    prov={"local:Loop":p}
    snaps={("x1",):"x1",("x2",):"x2"}
    a=compile_native(r.realization,core,prov,blocks=2,observables={("x1",):"a",("x2",):"b"},snapshots=snaps)
    b=compile_native(r.realization,core,prov,blocks=2,observables={("x2",):"b",("x1",):"a"},snapshots=snaps)
    assert a.observations==b.observations
    assert a.receipt()["plan_id"]==b.receipt()["plan_id"]


def test_step_sourced_gen_zero_uses_init_cascade_not_default(core,tmp_path):
    """A process reading a `previous` input from a Step-written store must seed its
    gen-0 from the post-init-cascade value (the Step runs at composite init), not
    the raw store _default -- otherwise native diverges from the Python executor at
    the first barrier (ADR-A1)."""
    from process_bigraph import Step
    from viva_compiler.native import Provider,compile_native
    class A(Process):   # process: reads s1 (previous), writes s2
        contract=ProcessContract(face={"inputs":{"x":"overwrite[integer]"},"outputs":{"y":"overwrite[integer]"}})
        def inputs(self):return {"x":"overwrite[integer]"}
        def outputs(self):return {"y":"overwrite[integer]"}
        def update(self,state,interval):return {"y":state["x"]*2}
    class B(Step):      # step: at init sets s1 = x+100 (x from s2), != s1._default
        contract=ProcessContract(face={"inputs":{"x":"overwrite[integer]"},"outputs":{"y":"overwrite[integer]"}})
        def inputs(self):return {"x":"overwrite[integer]"}
        def outputs(self):return {"y":"overwrite[integer]"}
        def update(self,state):return {"y":state["x"]+100}
    core.register_link("A",A);core.register_link("B",B)
    d={"s1":{"_type":"overwrite[integer]","_default":0},"s2":{"_type":"overwrite[integer]","_default":5},
       "a":{"_type":"process","interval":1.,"address":"local:A","inputs":{"x":["s1"]},"outputs":{"y":["s2"]}},
       "b":{"_type":"step","address":"local:B","inputs":{"x":["s2"]},"outputs":{"y":["s1"]}}}
    r=build(d,{},core);assert r.realization,r.receipt.findings
    # the authoritative gen-0 after the zero-time step cascade
    comp=materialize(r.realization,plan(r.realization),core);comp.run(0.0)
    cascade_s1=int(comp.state["s1"])
    assert cascade_s1==105 and cascade_s1!=d["s1"]["_default"]   # the step actually moved it
    lib=tmp_path/"mock.so";lib.touch()
    provs={"local:A":Provider(str(lib),"",{"x":("i64",())},{"y":("i64",())},1.0),
           "local:B":Provider(str(lib),"",{"x":("i64",())},{"y":("i64",())},1.0)}
    np_plan=compile_native(r.realization,core,provs,blocks=2,observables={("s2",):"s2"})
    s1_initial=[i.values for i in np_plan.initials if i.source=="b"][0]
    assert s1_initial==(cascade_s1,)   # lowering seeds gen-0 from the cascade, not _default (0)
