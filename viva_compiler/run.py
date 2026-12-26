"""Run any PBML model file against a library manifest — no per-model Python.

    python -m viva_compiler.run model.pbml.json --library library.json --steps 5

The model file is data; the library manifest supplies the handler classes it
names by string. Trust boundary (ADR-A2): the model never imports anything —
only the library does, so treat the manifest like code.

Library manifest (v0.1): a ``components`` map of name -> ``{"draft": <signature>}``
(a pure signature, built inline) or ``{"import": "module:Attribute"}``.
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

from process_bigraph import Composite, DraftProcess, allocate_core, draft_process

from viva_compiler import build, load_model


class PBMLRunError(Exception):
    """A model or library document could not be resolved or run."""


@contextmanager
def _sys_path(extra: Path):
    sys.path.insert(0, str(extra))
    try:
        yield
    finally:
        try:
            sys.path.remove(str(extra))
        except ValueError:
            pass


def _import_object(spec: str, base_dir: Path):
    if ":" not in spec:
        raise PBMLRunError(f"import spec must be 'module:Attribute', got {spec!r}")
    mod_name, _, attr = spec.partition(":")
    try:
        with _sys_path(base_dir):
            module = importlib.import_module(mod_name)
    except ImportError as e:
        raise PBMLRunError(f"{spec!r}: cannot import module {mod_name!r}: {e}") from e
    try:
        return getattr(module, attr)
    except AttributeError as e:
        raise PBMLRunError(f"{spec!r}: no attribute {attr!r} in {mod_name!r}") from e


def register_library(manifest: dict, core, base_dir: Path):
    """Register every component the (trusted) manifest declares into ``core``."""
    if manifest.get("pbml_library") != "0.1":
        raise PBMLRunError(f"unsupported library version {manifest.get('pbml_library')!r}")
    components = manifest.get("components")
    if not isinstance(components, dict) or not components:
        raise PBMLRunError("library manifest has no 'components'")
    for name, comp in components.items():
        if not isinstance(comp, dict):
            raise PBMLRunError(f"component {name!r} must be a mapping")
        if "draft" in comp:
            spec = comp["draft"]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")

                @draft_process(name=name, inputs=spec["inputs"], outputs=spec["outputs"],
                               contract=spec.get("contract", {}))
                class _Draft(DraftProcess):
                    pass

            core.register_link(name, _Draft)
        elif "import" in comp:
            core.register_link(name, _import_object(comp["import"], base_dir))
        else:
            raise PBMLRunError(f"component {name!r} needs a 'draft' or 'import' key")
    return list(components)


def run_pbml(model: dict, core, steps: int = 1):
    """Lower -> build -> run. Returns ``(receipt, trajectory)``, where trajectory
    maps each exposed output to its value after each step. Handlers must already
    be registered in ``core``."""
    receipt = build(load_model(model).request, core)
    if receipt.status != "resolved":
        raise PBMLRunError(f"build did not resolve: status={receipt.status!r}")
    exposed = list(model.get("expose", {}).get("outputs", {}).items())
    composite = Composite({"state": receipt.graph}, core=core)
    trajectory = {name: [] for name, _ in exposed}
    for _ in range(max(0, steps)):
        composite.run(1.0)
        for name, store in exposed:
            trajectory[name].append(composite.state[store])
    return receipt, trajectory


def run_files(model_path, library_path, steps: int):
    """Read the model + optional library (handlers resolve relative to its file)."""
    model = json.loads(Path(model_path).read_text())
    core = allocate_core()
    if library_path is not None:
        library_path = Path(library_path).resolve()
        register_library(json.loads(library_path.read_text()), core, library_path.parent)
    return run_pbml(model, core, steps)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m viva_compiler.run",
        description="Load, build and run a PBML model file against a library manifest.")
    ap.add_argument("model", help="path to a PBML model file (*.pbml.json)")
    ap.add_argument("--library", help="path to a trusted library manifest that resolves handlers")
    ap.add_argument("--steps", type=int, default=5, help="unit steps to run (default 5)")
    args = ap.parse_args(argv)

    receipt, trajectory = run_files(args.model, args.library, args.steps)
    model_name = json.loads(Path(args.model).read_text()).get("name", "?")
    print(f"model        : {model_name}  ({Path(args.model).name})")
    print(f"build status : {receipt.status}")
    print(f"graph_digest : {receipt.pin.graph_digest[:16]}...")
    print(f"running {args.steps} steps:")
    for name, series in trajectory.items():
        pretty = ", ".join(f"{v:g}" if isinstance(v, (int, float)) else str(v) for v in series)
        print(f"  {name}: [{pretty}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
