"""General PBML runner: load a PBML model FILE + a trusted library manifest,
resolve its handlers, build the native graph, and run it — with **no per-model
Python**.

    python -m viva_compiler.run model.pbml.json --library library.json --steps 5

This closes most of the gap between "the method is general" (``load_model`` →
``build`` → ``Composite`` already work for any model) and "just run the file":
the one thing an example previously wrote by hand was registering the handler
classes a PBML document names by string (``kind`` / ``handler``). Here a
**library manifest** supplies them instead, so the model and its wiring stay
pure data.

Trust boundary (per the migration plan's Library record, ADR-A2): the **model
file is DATA** — it names components by string and declares wiring; it never
triggers an import. The **library manifest is TRUSTED** — it names Python to
import and register, so treat it like code. Only components the library
explicitly declares are imported; nothing is auto-discovered. (The remaining
E02 piece is resolving those names from a *signed, pinned* catalog rather than a
local manifest — this runner is the pre-catalog, explicit-manifest form.)

Library manifest (v0.1)::

    {
      "pbml_library": "0.1",
      "name": "secreting-cell-lib",
      "components": {
        "Cell":     {"draft":  {"inputs": {"level": "float"},
                                "outputs": {"level": "float"}, "contract": {}}},
        "Secretor": {"import": "secretor_impl:Secretor"}
      }
    }

A ``draft`` component is a pure semantic signature, built inline (no import). An
``import`` component names ``module:Attribute`` to import and register.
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
    """A model/library document could not be resolved or run."""


@contextmanager
def _sys_path(extra: Path):
    """Temporarily expose a directory on sys.path so the library's modules resolve."""
    extra = str(extra)
    sys.path.insert(0, extra)
    try:
        yield
    finally:
        try:
            sys.path.remove(extra)
        except ValueError:
            pass


def _import_object(spec: str, base_dir: Path):
    """Import ``module:Attribute`` (resolved against base_dir on the path)."""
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
    """Register every component the TRUSTED manifest declares into ``core``.

    A ``draft`` is built inline from its signature; an ``import`` names
    ``module:Attribute`` to import. Returns the list of registered names.
    """
    if manifest.get("pbml_library") != "0.1":
        raise PBMLRunError(f"unsupported library version {manifest.get('pbml_library')!r}")
    components = manifest.get("components")
    if not isinstance(components, dict) or not components:
        raise PBMLRunError("library manifest has no 'components'")
    registered = []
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
        registered.append(name)
    return registered


def run_pbml(model: dict, core, steps: int = 1):
    """Lower (front end) → build (bind/audit/receipt) → run. Returns
    ``(receipt, trajectory)`` where trajectory maps each exposed output to its
    value after each step. Handlers must already be registered in ``core``.
    """
    loaded = load_model(model)
    receipt = build(loaded.request, core)
    if receipt.status != "resolved":
        raise PBMLRunError(f"build did not resolve: status={receipt.status!r}; "
                           f"receipt={getattr(receipt, 'findings', '')}")
    exposed = list(model.get("expose", {}).get("outputs", {}).items())  # (name, store)
    composite = Composite({"state": receipt.graph}, core=core)
    trajectory = {name: [] for name, _ in exposed}
    for _ in range(max(0, steps)):
        composite.run(1.0)
        for name, store in exposed:
            trajectory[name].append(composite.state[store])
    return receipt, trajectory


def run_files(model_path: Path, library_path: Path | None, steps: int):
    """File-level entry: read the model + (optional) library, run, return
    ``(receipt, trajectory)``. The library resolves relative to its own file."""
    model = json.loads(Path(model_path).read_text())
    core = allocate_core()
    if library_path is not None:
        library_path = Path(library_path).resolve()
        register_library(json.loads(library_path.read_text()), core, library_path.parent)
    return run_pbml(model, core, steps)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m viva_compiler.run",
        description="Load, build and run a PBML model file against a trusted library manifest.")
    ap.add_argument("model", help="path to a PBML model file (*.pbml.json)")
    ap.add_argument("--library", help="path to a TRUSTED library manifest that resolves handlers")
    ap.add_argument("--steps", type=int, default=5, help="number of unit steps to run (default 5)")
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
