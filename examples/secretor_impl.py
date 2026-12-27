"""A reusable process implementation a PBML library can pin by ``module:Attribute``."""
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
