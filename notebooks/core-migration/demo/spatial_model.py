"""Small synthetic spatial tissue fixture; uses actual Process Bigraph edges.
Parameters are illustrative, not calibrated biology.
"""
from __future__ import annotations
import numpy as np
from bigraph_schema.schema import Site
from bigraph_schema.assembly import ReactionRule, Absent
from bigraph_schema.contract import ProcessContract, narrow_condition
from bigraph_schema.checked import checked_fill, checked_tensor
from process_bigraph import Process, Step, DraftProcess, draft_process, allocate_core
from viva_compiler import build, plan, materialize

N = 16
FIELD = f"array[{N}|{N},float]"
FRAME = {"basis": "amount_per_bin", "frame": "periodic_16x16", "axes": ["y", "x"]}
DT = 0.2
PINS = {
    "bigraph-schema": "f37c0b1e56e817ba0c753ad7dbcda4fd5c08d542",
    "process-bigraph": "f8114a0f21f0d3a47f763f4c96475e0399a7ede0",
    "viva-compiler": "62cb188f47dbb90fe78ff30c894535bdae8c305c",
    "migration": "local-core-pilot-v0.1",
}


def contract(inputs, outputs, quantities, description):
    return ProcessContract(
        summary=description,
        face={"inputs": inputs, "outputs": outputs},
        coupling={d: {p: dict(FRAME, quantity=quantities[p],
                             mode="read" if d == "inputs" else "delta")
                      for p in ports if p != "total"}
                  for d, ports in (("inputs", inputs), ("outputs", outputs))},
    )


def laplacian(x):
    return sum(np.roll(x, offset, axis=axis) for axis in (0, 1) for offset in (-1, 1)) - 4*x


class NutrientDiffusion(Process):
    config_schema = {"diffusivity": {"_type": "float", "_default": 0.4}}
    contract = contract({"nutrient": FIELD}, {"nutrient": FIELD},
                        {"nutrient": "nutrient"}, "Periodic finite-difference nutrient transport")
    contract = narrow_condition(contract, "post", "abs(sum(outputs.nutrient)) <= tol",
                                name="conserve_diffusing_nutrient", tol=1e-10)
    def inputs(self): return {"nutrient": FIELD}
    def outputs(self): return {"nutrient": FIELD}
    def update(self, state, interval):
        return {"nutrient": interval*self.config["diffusivity"]*laplacian(state["nutrient"])}


class SignalTransport(Process):
    config_schema = {"diffusivity": {"_type": "float", "_default": 0.2},
                     "decay": {"_type": "float", "_default": 0.1}}
    contract = contract({"signal": FIELD}, {"signal": FIELD}, {"signal": "mediator"},
                        "Mediator diffusion and first-order clearance")
    def inputs(self): return {"signal": FIELD}
    def outputs(self): return {"signal": FIELD}
    def update(self, state, interval):
        s = state["signal"]
        return {"signal": interval*(self.config["diffusivity"]*laplacian(s) - self.config["decay"]*s)}


UP_IN = {"nutrient": FIELD, "biomass": FIELD, "signal": FIELD}
UP_OUT = {"nutrient": FIELD, "biomass": FIELD}


@draft_process(name="Uptake", inputs=UP_IN, outputs=UP_OUT,
               contract={"summary": "Converts nutrient to biomass; cell-type-specific regulation"})
class Uptake(DraftProcess):
    pass


class MonodUptake(Process):
    config_schema = {"rate": {"_type": "float", "_default": 0.35},
                     "signal_sensitivity": {"_type": "float", "_default": 0.0},
                     "half_saturation": {"_type": "float", "_default": 0.25}}
    contract = contract(UP_IN, UP_OUT, {"nutrient": "nutrient", "biomass": "biomass", "signal": "mediator"},
                        "Local Monod uptake, biomass gain and mediator feedback")
    contract = narrow_condition(contract, "post", "abs(sum(outputs.nutrient) + sum(outputs.biomass)) <= tol",
                                name="stoichiometric_conservation", tol=1e-10)
    def inputs(self): return UP_IN
    def outputs(self): return UP_OUT
    def update(self, state, interval):
        n, b, s = (state[k] for k in ("nutrient", "biomass", "signal"))
        flux = self.config["rate"]*b*n/(self.config["half_saturation"]+n)
        flux *= 1/(1+self.config["signal_sensitivity"]*s)
        delta = np.minimum(n, interval*flux)
        return {"nutrient": -delta, "biomass": delta}


class SignalSecretion(Process):
    config_schema = {"rate": {"_type": "float", "_default": 0.12}}
    contract = contract({"nutrient": FIELD, "biomass": FIELD}, {"signal": FIELD},
                        {"nutrient": "nutrient", "biomass": "biomass", "signal": "mediator"},
                        "Stress-dependent signal secretion by immune biomass")
    def inputs(self): return {"nutrient": FIELD, "biomass": FIELD}
    def outputs(self): return {"signal": FIELD}
    def update(self, state, interval):
        return {"signal": interval*self.config["rate"]*state["biomass"]/(0.2+state["nutrient"])}


class MassLedger(Step):
    contract = ProcessContract(summary="Measure the discrete nutrient + biomass ledger",
                               face={"inputs": {"nutrient": FIELD, "ep": FIELD, "im": FIELD},
                                     "outputs": {"total": "overwrite[float]"}})
    def inputs(self): return self.contract.face["inputs"]
    def outputs(self): return self.contract.face["outputs"]
    def update(self, state):
        return {"total": float(sum(np.sum(state[k]) for k in ("nutrient", "ep", "im")))}


def make_core():
    c = allocate_core(strict=True)
    c.register_contract("UptakeContract", MonodUptake.contract)
    for cls in (NutrientDiffusion, SignalTransport, Uptake, MonodUptake, SignalSecretion, MassLedger):
        c.register_link(cls.__name__, cls)
    return c


def field(value):
    return {"_type": "array", "_shape": [N,N], "_data": "float64", "_default": np.asarray(value).tolist()}


def edge(address, inputs, outputs, config=None, kind="process"):
    result = {"_type": kind, "address": "local:"+address, "config": config or {},
              "inputs": inputs, "outputs": outputs}
    if kind == "process":
        result["interval"] = DT
    return result


def initial_fields():
    y,x=np.mgrid[0:N,0:N]
    nutrient = 0.45+1.0*np.exp(-((x-3)**2+(y-3)**2)/25)
    ep = 0.12*np.exp(-((x-5)**2+(y-8)**2)/9)*(x < 8)
    im = 0.10*np.exp(-((x-11)**2+(y-8)**2)/7)*(x >= 8)
    return nutrient, np.zeros_like(nutrient), ep, im


def assemble(core):
    n,s,ep,im=initial_fields()
    environment={"nutrient":field(n), "signal":field(s),
                 "diffuse":edge("NutrientDiffusion", {"nutrient":["nutrient"]},{"nutrient":["nutrient"]}),
                 "signal_transport":edge("SignalTransport", {"signal":["signal"]},{"signal":["signal"]}),
                 "total":{"_type":"overwrite[float]","_default":0.0}}
    open_cells={"epithelial":Site(), "immune":Site()}
    immune={"biomass":field(im), "cap":{"_type":"immune_uptake","rate":0.28},
            "secrete":edge("SignalSecretion", {"nutrient":["..","nutrient"],"biomass":["biomass"]},
                           {"signal":["..","signal"]})}
    epithelial={"biomass":field(ep),"cap":{"_type":"epithelial_uptake","rate":0.46}}
    tissue=checked_tensor(environment, open_cells)
    tissue=checked_fill(core,tissue,{"epithelial":epithelial,"immune":immune})
    tissue["ledger"]=edge("MassLedger",{"nutrient":["nutrient"],"ep":["epithelial","biomass"],
                                      "im":["immune","biomass"]},{"total":["total"]},kind="step")
    return {"tissue":tissue}


def rule(control, sensitivity):
    # Native rule consumes a unique capability; config parameter is captured.
    reaction = ReactionRule(
        redex={"cap":{"_type":control,"rate":Site()}, "uptake":Absent()},
        reactum={"uptake":edge("Uptake", {"nutrient":["..","nutrient"],"biomass":["biomass"],
                                         "signal":["..","signal"]},
                               {"nutrient":["..","nutrient"],"biomass":["biomass"]},
                               {"rate":Site(),"signal_sensitivity":sensitivity})},
        instantiation={"rate":"rate"}, label="elaborate "+control)
    reaction.reactum["uptake"]["address"]={"_type":"site","_sort":"UptakeContract"}
    return reaction


def semantics():
    return {("tissue","nutrient"):dict(FRAME,quantity="nutrient"),
            ("tissue","signal"):dict(FRAME,quantity="mediator"),
            ("tissue","epithelial","biomass"):dict(FRAME,quantity="biomass"),
            ("tissue","immune","biomass"):dict(FRAME,quantity="biomass")}


def build_tissue(core, *, feedback=8.0):
    return build(assemble(core), {f"tissue/{cell}/uptake":{"handler":"MonodUptake"} for cell in ("epithelial","immune")}, core,
                 rules=[rule("epithelial_uptake",feedback),rule("immune_uptake",0.0)],
                 abstract_types={"epithelial_uptake","immune_uptake"},
                 store_semantics=semantics(),source_pins=PINS)


def simulate(core, realization, scheduler="scan", *, duration=10.0, sample=0.2):
    comp=materialize(realization,plan(realization,scheduler=scheduler),core)
    def record():
        t=comp.state["tissue"]
        return { "nutrient":np.array(t["nutrient"],copy=True),
                 "signal":np.array(t["signal"],copy=True),
                 "epithelial":np.array(t["epithelial"]["biomass"],copy=True),
                 "immune":np.array(t["immune"]["biomass"],copy=True), "total":float(t["total"])}
    snapshots=[record()]
    # The ledger Step fires after the first process tick; calculate the t=0 baseline directly.
    snapshots[0]["total"] = float(sum(snapshots[0][k].sum() for k in ("nutrient","epithelial","immune")))
    for _ in range(round(duration/sample)):
        comp.run(sample)
        snapshots.append(record())
    return np.arange(len(snapshots))*sample, snapshots, comp


def load_and_build(core, directory, *, feedback=None):
    """Fixture loader: trusted rule IDs, no dynamic import or eval."""
    import yaml
    from pathlib import Path
    directory=Path(directory)
    source=yaml.safe_load((directory/"tissue.model.yaml").read_text())
    request=yaml.safe_load((directory/"tissue.build.yaml").read_text())
    rules=[]
    for spec in request["rules"]:
        if spec["id"] not in ("epithelial_uptake","immune_uptake"):
            raise ValueError("unknown rule ID")
        sensitivity=feedback if feedback is not None and spec["id"]=="epithelial_uptake" else spec["feedback"]
        rules.append(rule(spec["id"],sensitivity))
    metadata={tuple(q["path"]):{k:v for k,v in q.items() if k!="path"} for q in request["store_semantics"]}
    return build(source,request["handler_env"],core,rules=rules,
                 abstract_types=request["abstract_types"],max_steps=request["max_steps"],
                 store_semantics=metadata,source_pins=request["source_pins"])
