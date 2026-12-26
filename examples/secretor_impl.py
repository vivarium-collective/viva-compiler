"""The reusable IMPLEMENTATION a PBML library points at — not per-model glue.

A real simulator/process lives in a package like this; a library manifest pins
it by ``module:Attribute`` so any model that names ``Secretor`` can use it
without the model carrying Python. (Contrast the old ``secreting_cell.py``,
which had to define AND register this inline.)
"""
from process_bigraph import Process


class Secretor(Process):
    """Adds ``rate * interval`` to whatever store its output is wired to."""
    config_schema = {"rate": {"_type": "float", "_default": 2.0}}

    def inputs(self):
        return {"level": "float"}

    def outputs(self):
        return {"level": "float"}

    def update(self, state, interval):
        return {"level": self.config["rate"] * interval}
