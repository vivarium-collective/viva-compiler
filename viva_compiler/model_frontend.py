"""C04: the PBML ``load_model`` front end — a declarative domain source language that
*lowers* to a :class:`~viva_compiler.build_request.BuildRequest`, never a second graph.

Per ADR-PBML-A1, a domain DSL is a **source language (front end) only**: its meaning must
lower to the one authoritative native typed graph with an **inspectable derivation**, and an
AST that cannot lower is **rejected, not silently reinterpreted**. This module is exactly
that for a small PBML v0.1 model document: :func:`load_model` parses the source, lowers each
construct to its native fragment, and returns a :class:`LoadedModel` carrying the resulting
``BuildRequest`` plus a **derivation** — the reference-path mapping from every source element
to the native path it produced. It does no binding or execution; hand the ``request`` to
:func:`~viva_compiler.build_request.build` to resolve it to the same open native graph and a
content-addressed receipt (ADR-PBML-A3). Lowering is pure data→data and deterministic.

A PBML v0.1 model document::

    {
      "pbml_model": "0.1",
      "name": "open-cell-field",
      "stores":    {"field": {"type": "float", "default": 0.0}},
      "processes": {"cell": {"kind": "Cell", "handler": "CellImpl", "interval": 1.0,
                             "inputs": {}, "outputs": {"secretion": "field"}}},
      "expose":    {"outputs": {"field": "field"}},
    }

Sugar it removes: a wire is written as a bare store *name* (lowered to a ``[name]`` path) or
an explicit path list; ``stores``/``processes`` sections instead of a flat typed dict; a
process's ``kind`` becomes a ``local:<kind>`` address and its ``handler`` becomes the build's
handler binding. Everything else — binding, contracts, determinism, receipts — is the native
pipeline's job, unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from .build_request import build

SUPPORTED_MODEL_VERSIONS = frozenset({"0.1"})

_PROCESS_KEYS = frozenset(
    {"kind", "handler", "config", "interval", "inputs", "outputs", "init", "refine"})
_STORE_KEYS = frozenset({"type", "default"})
_TOP_KEYS = frozenset({"pbml_model", "name", "stores", "processes", "expose"})


class PBMLModelError(Exception):
    """Raised when a PBML model document cannot be lowered to the native graph — an
    unsupported version, a malformed or unknown construct, or a reference that cannot
    resolve to a native fragment. The front end fails closed (ADR-PBML-A1); it never
    reinterprets an AST it cannot lower."""


@dataclass(frozen=True)
class LoadedModel:
    """The result of :func:`load_model`.

    - ``version``: the document's ``pbml_model`` version.
    - ``name``: the document's ``name`` (``None`` if absent).
    - ``request``: the lowered ``BuildRequest`` dict, ready for
      :func:`~viva_compiler.build_request.build`.
    - ``derivation``: the inspectable reference-path mapping — one record per lowered
      source element, ``{source, kind, native_path?, ...}`` — so a reviewer can read *how*
      each PBML construct became native structure, not just that it did.
    """
    version: str
    name: Optional[str]
    request: dict
    derivation: tuple


def _lower_wire(value, where: str):
    """A domain wire is a bare store name (→ a one-step path) or an explicit path list."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, list):
        return list(value)
    raise PBMLModelError(
        f"{where}: a wire must be a store name or a path list, got {type(value).__name__}")


def _lower_store(name: str, spec, derivation: list) -> dict:
    if not isinstance(spec, dict):
        raise PBMLModelError(f"store {name!r} must be a mapping")
    unknown = set(spec) - _STORE_KEYS
    if unknown:
        raise PBMLModelError(f"store {name!r} has unknown key(s): {sorted(unknown)}")
    typ = spec.get("type")
    if not isinstance(typ, str) or not typ:
        raise PBMLModelError(f"store {name!r} must declare a string 'type'")
    node = {"_type": typ}
    if "default" in spec:
        node["_default"] = spec["default"]
    derivation.append(
        {"source": f"stores.{name}", "native_path": name, "kind": "store", "type": typ})
    return node


def _lower_process(name: str, spec, derivation: list):
    if not isinstance(spec, dict):
        raise PBMLModelError(f"process {name!r} must be a mapping")
    unknown = set(spec) - _PROCESS_KEYS
    if unknown:
        raise PBMLModelError(f"process {name!r} has unknown key(s): {sorted(unknown)}")
    kind = spec.get("kind")
    if not isinstance(kind, str) or not kind:
        raise PBMLModelError(f"process {name!r} must declare a string 'kind'")
    node = {
        "_type": "process",
        "address": f"local:{kind}",
        "config": spec.get("config") or {},
        "interval": spec.get("interval", 1.0),
        "inputs": {p: _lower_wire(w, f"processes.{name}.inputs.{p}")
                   for p, w in (spec.get("inputs") or {}).items()},
        "outputs": {p: _lower_wire(w, f"processes.{name}.outputs.{p}")
                    for p, w in (spec.get("outputs") or {}).items()},
    }
    handler_spec = None
    if "handler" in spec:
        handler_spec = {"handler": spec["handler"]}
        for key in ("init", "refine"):
            if key in spec:
                handler_spec[key] = spec[key]
    for p, w in node["inputs"].items():
        derivation.append({"source": f"processes.{name}.inputs.{p}",
                           "native_path": f"{name}.inputs.{p}", "kind": "wire", "wire": w})
    for p, w in node["outputs"].items():
        derivation.append({"source": f"processes.{name}.outputs.{p}",
                           "native_path": f"{name}.outputs.{p}", "kind": "wire", "wire": w})
    derivation.append({"source": f"processes.{name}", "native_path": name, "kind": "process",
                       "address": node["address"],
                       "handler": handler_spec["handler"] if handler_spec else None})
    return node, kind, handler_spec


def _lower_expose(expose, derivation: list) -> dict:
    unknown = set(expose) - {"inputs", "outputs"}
    if unknown:
        raise PBMLModelError(f"'expose' has unknown key(s): {sorted(unknown)}")
    out = {}
    for role in ("inputs", "outputs"):
        role_map = expose.get(role) or {}
        if not isinstance(role_map, dict):
            raise PBMLModelError(f"'expose.{role}' must be a mapping")
        lowered = {}
        for name, wire in role_map.items():
            w = _lower_wire(wire, f"expose.{role}.{name}")
            lowered[name] = w
            derivation.append({"source": f"expose.{role}.{name}", "kind": "open",
                               "role": role, "name": name, "wire": w})
        if lowered:
            out[role] = lowered
    return out


def load_model(doc) -> LoadedModel:
    """Lower a PBML v0.1 model document to a :class:`LoadedModel`. Fails closed
    (:class:`PBMLModelError`) on an unsupported ``pbml_model`` version, an unknown top-level
    section, a store/process name collision, two processes of the same ``kind`` bound to
    different handlers, or any construct that cannot lower. Pure: it does not bind,
    execute, or mutate the document."""
    if not isinstance(doc, dict):
        raise PBMLModelError("PBML model must be a mapping")
    version = doc.get("pbml_model")
    if version not in SUPPORTED_MODEL_VERSIONS:
        raise PBMLModelError(
            f"unsupported pbml_model {version!r} "
            f"(supported: {sorted(SUPPORTED_MODEL_VERSIONS)})")
    unknown = set(doc) - _TOP_KEYS
    if unknown:
        raise PBMLModelError(f"unknown PBML section(s): {sorted(unknown)}")

    stores = doc.get("stores") or {}
    processes = doc.get("processes") or {}
    expose = doc.get("expose") or {}
    for section, val in (("stores", stores), ("processes", processes), ("expose", expose)):
        if not isinstance(val, dict):
            raise PBMLModelError(f"'{section}' must be a mapping")
    overlap = set(stores) & set(processes)
    if overlap:
        raise PBMLModelError(f"name(s) used by both a store and a process: {sorted(overlap)}")

    model: dict = {}
    handlers: dict = {}
    derivation: list = []

    for sname, sspec in stores.items():
        model[sname] = _lower_store(sname, sspec, derivation)
    for pname, pspec in processes.items():
        node, kind, handler_spec = _lower_process(pname, pspec, derivation)
        model[pname] = node
        if handler_spec is not None:
            if kind in handlers and handlers[kind] != handler_spec:
                raise PBMLModelError(
                    f"two processes bind kind {kind!r} to different handlers: "
                    f"{handlers[kind]} vs {handler_spec}")
            handlers[kind] = handler_spec

    open_interface = _lower_expose(expose, derivation)
    request = {"pbml_version": "0.1", "model": model,
               "handlers": handlers, "open": open_interface}
    return LoadedModel(version=version, name=doc.get("name"),
                       request=request, derivation=tuple(derivation))


def build_model(doc, core, *, rules=None):
    """Convenience: lower a PBML document and resolve it in one call. Returns
    ``(LoadedModel, BuildReceipt)`` — the front end's derivation plus the native pipeline's
    receipt. Raises :class:`PBMLModelError` only for a document that cannot lower; a
    document that lowers but does not bind comes back as a ``rejected``/``blocked`` receipt
    (the native pipeline's verdict, not a reinterpretation)."""
    loaded = load_model(doc)
    return loaded, build(loaded.request, core, rules=rules)
