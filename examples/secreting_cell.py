"""End-to-end PBML example: a declarative model FILE that compiles AND runs.

    python examples/secreting_cell.py

The model itself is text — ``examples/secreting_cell.pbml.json`` — not Python. This script
only *loads* it: a cell secretes into a field store. The PBML document names *what* to run
(``kind`` / ``handler``) and *how it is wired*; ``load_model`` lowers it to the native
BuildRequest, ``build`` binds the draft to the real process and audits it, and the resolved
native graph runs as an ordinary process-bigraph Composite — the field accumulates over time.
"""
import json
import warnings
from pathlib import Path

from process_bigraph import Composite, DraftProcess, Process, allocate_core, draft_process

from viva_compiler import build, load_model

PBML_FILE = Path(__file__).with_name("secreting_cell.pbml.json")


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


def main():
    core = allocate_core()
    core.register_link("Cell", Cell)
    core.register_link("Secretor", Secretor)

    # The model is TEXT on disk — read and parse it.
    pbml = json.loads(PBML_FILE.read_text())
    print(f"loaded PBML model {pbml['name']!r} from {PBML_FILE.name}\n")

    # Lower (front end) + build (bind -> audit -> receipt).
    loaded = load_model(pbml)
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
