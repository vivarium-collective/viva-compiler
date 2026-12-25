"""End-to-end PBML example: a declarative model TEXT that compiles AND runs.

    python examples/secreting_cell.py

A cell secretes into a field store. The PBML document names *what* to run (``kind`` /
``handler``) and *how it is wired*; ``load_model`` lowers it to the native BuildRequest,
``build`` binds the draft to the real process and audits it, and the resolved native graph
runs as an ordinary process-bigraph Composite — the field accumulates over time.
"""
import json
import warnings

from process_bigraph import Composite, DraftProcess, Process, allocate_core, draft_process

from viva_compiler import build, load_model


# A real process: adds `rate * interval` to whatever store its output is wired to.
class Secretor(Process):
    config_schema = {"rate": {"_type": "float", "_default": 2.0}}

    def inputs(self):  return {"level": "float"}
    def outputs(self): return {"level": "float"}

    def update(self, state, interval):
        return {"level": self.config["rate"] * interval}


# Its draft: the semantic signature that the PBML `kind` refers to, with no implementation.
with warnings.catch_warnings():
    warnings.simplefilter("ignore")

    @draft_process(name="Cell", inputs={"level": "float"}, outputs={"level": "float"},
                   contract={})
    class Cell(DraftProcess):
        pass


# The PBML model document — the declarative source a user writes.
PBML = {
    "pbml_model": "0.1",
    "name": "secreting-cell",
    "stores":    {"field": {"type": "float", "default": 0.0}},
    "processes": {"cell": {"kind": "Cell", "handler": "Secretor",
                           "config": {"rate": 2.0}, "interval": 1.0,
                           "inputs":  {"level": "field"},
                           "outputs": {"level": "field"}}},
    "expose":    {"outputs": {"field": "field"}},
}


def main():
    core = allocate_core()
    core.register_link("Cell", Cell)
    core.register_link("Secretor", Secretor)

    # Lower (front end) + build (bind -> audit -> receipt).
    loaded = load_model(PBML)
    receipt = build(loaded.request, core)
    print("build status :", receipt.status)
    print("source map   :", receipt.source_map["cell"])
    print("graph_digest :", receipt.pin.graph_digest[:16], "...")
    print("bound graph  :", json.dumps(receipt.graph, indent=2))
    assert receipt.status == "resolved"

    # Run the compiled native graph.
    composite = Composite({"state": receipt.graph}, core=core)
    print("\nrunning 5 steps (rate = 2.0 / step):")
    for t in range(1, 6):
        composite.run(1.0)
        print(f"  t={t}  field = {composite.state['field']}")


if __name__ == "__main__":
    main()
