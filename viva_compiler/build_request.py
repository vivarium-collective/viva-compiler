"""C04a: a versioned Model / BuildRequest parser over the checked native assembly.

A **BuildRequest** is a versioned, declarative document that names a semantic *model*
(draft processes + stores + wiring), the *handlers* that resolve its drafts, an optional
elaboration rule set, and the *open* interface it exposes. :func:`build` resolves it to a
bound, open native graph using ONLY the checked primitives:

* ``bigraph_schema.normal_form.reduce_to_normal_form`` (C01b) — elaboration, when rules
  are supplied — with its labeled stopping outcome;
* :func:`viva_compiler.compile_composite` (C03a) — the hardened, fail-closed binding;
* ``process_bigraph.contract_static.static_audit`` (C02a) — the static contract check.

It returns a :class:`BuildReceipt` whose status is ``resolved`` / ``blocked`` /
``rejected`` and which carries an **explicit source mapping** from each graph node back to
the request element that produced it.

**What ``resolved`` means — and does not.** ``resolved`` certifies that every draft was
bound by a conforming handler, every address resolves, every declared ``open`` path
exists, and no *contracted* obligation is violated. The static audit is contract-gated: a
process that declares no semantic contract contributes no obligations, so ``resolved`` is
*not* a blanket guarantee of runnability — it is as strong as the contracts the model
carries. It is a construction result, not an execution result.

**Pure and deterministic.** The construction pass is data→data: it makes no hidden Python
or LLM calls and does not mutate the request. Rebuilding the same request yields an
identical graph: the binding is a pure functor, the reducer is content-canonical, and
:func:`build` canonicalizes any edges the reducer mints (``reduce_to_normal_form`` draws
fresh edge ids from a process-global counter, so without this a minted ``LinkVar`` edge
would differ run to run) before returning.

``blocked`` vs ``rejected``: *rejected* is an invalid request (unknown version, malformed,
a handler that does not conform, an unresolvable address, an ``open`` path with no backing
store) — fail closed. *blocked* is a well-formed request the checked assembly could not
fully resolve yet (elaboration did not reach a normal form, or a contracted obligation is
unsatisfied) — a surfaced incompleteness, not a guess.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

from bigraph_schema.normal_form import (
    NO_MATCH, QUIESCENCE, reduce_to_normal_form,
)
from process_bigraph.contract_static import static_audit

from .compiler import (
    CompileError, _draft_name, _iter_processes_with_paths, compile_composite,
)

SUPPORTED_VERSIONS = frozenset({"0.1"})

RESOLVED = "resolved"
BLOCKED = "blocked"
REJECTED = "rejected"

_FRESH_EDGE = re.compile(r"^~e_\d+$")


class BuildRequestError(Exception):
    """Raised by :func:`parse_build_request` for a malformed or unversioned request.
    :func:`build` turns it into a ``rejected`` receipt rather than propagating."""


@dataclass(frozen=True)
class BuildRequest:
    """A parsed, validated build request.

    - ``version``: the ``pbml_version`` (one of :data:`SUPPORTED_VERSIONS`).
    - ``model``: the semantic composite document (draft processes + stores + wiring).
    - ``handlers``: the handler environment ``{DraftName: {handler, config?, init?, refine?}}``.
    - ``open_interface``: ``{inputs?: {...}, outputs?: {...}}`` — the boundary stores this
      graph exposes, so the resulting native graph is reusable (embeddable). Each exposed
      path is checked to exist in the built graph.
    """
    version: str
    model: dict
    handlers: dict
    open_interface: dict


def parse_build_request(doc) -> BuildRequest:
    """Parse and validate a BuildRequest document. Raises :class:`BuildRequestError`
    (fail closed) on a non-mapping request, an unsupported/missing ``pbml_version``, or a
    ``model``/``handlers``/``open`` of the wrong shape. Pure: it does not execute anything
    from the document."""
    if not isinstance(doc, dict):
        raise BuildRequestError("build request must be a mapping")
    version = doc.get("pbml_version")
    if version not in SUPPORTED_VERSIONS:
        raise BuildRequestError(
            f"unsupported pbml_version {version!r} "
            f"(supported: {sorted(SUPPORTED_VERSIONS)})")
    model = doc.get("model")
    if not isinstance(model, dict):
        raise BuildRequestError("'model' must be a mapping")
    handlers = doc.get("handlers", {})
    if not isinstance(handlers, dict):
        raise BuildRequestError("'handlers' must be a mapping")
    open_interface = doc.get("open", {}) or {}
    if not isinstance(open_interface, dict):
        raise BuildRequestError("'open' must be a mapping")
    return BuildRequest(version, model, handlers, open_interface)


@dataclass(frozen=True)
class BuildReceipt:
    """The outcome of :func:`build`.

    - ``status``: :data:`RESOLVED` / :data:`BLOCKED` / :data:`REJECTED`.
    - ``graph``: the bound native graph (``None`` when rejected before binding).
    - ``source_map``: ``{process_place_path: {draft, handler, source}}`` — provenance from
      the graph back to the request; ``source`` is ``"model"`` for a node present in the
      original model and ``"elaboration"`` for one a rule minted.
    - ``open_interface``: the exposed boundary stores, carried through so the graph is
      reusable.
    - ``trace``: the elaboration build steps (empty when no rules were applied).
    - ``detail``: a human-readable reason.
    - ``version``: the request's ``pbml_version`` (``None`` if it never parsed).
    - ``counterexample``: the reducer's rejected-selection witness when an ambiguous
      elaboration blocked the build; otherwise ``None``.
    """
    status: str
    graph: Optional[dict]
    source_map: dict
    open_interface: dict
    trace: tuple
    detail: str
    version: Optional[str]
    counterexample: object = None

    @property
    def ok(self) -> bool:
        return self.status == RESOLVED


def _collect_fresh_edges(node, names):
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(key, str) and _FRESH_EDGE.match(key):
                names.add(key)
            _collect_fresh_edges(value, names)
    elif isinstance(node, (list, tuple)):
        for item in node:
            if isinstance(item, str) and _FRESH_EDGE.match(item):
                names.add(item)
            else:
                _collect_fresh_edges(item, names)


def _rename_edges(node, rename):
    if isinstance(node, dict):
        return {(rename.get(k, k) if isinstance(k, str) else k): _rename_edges(v, rename)
                for k, v in node.items()}
    if isinstance(node, list):
        return [rename.get(x, x) if isinstance(x, str) else _rename_edges(x, rename)
                for x in node]
    if isinstance(node, tuple):
        return tuple(rename.get(x, x) if isinstance(x, str) else _rename_edges(x, rename)
                     for x in node)
    return node


def _canonicalize_fresh_edges(state):
    """Rename reducer-minted ``~e_<n>`` edges to a build-local, content-stable scheme so a
    process-global edge counter cannot leak into the result. Edges keep their relative mint
    order (the reducer is deterministic), so ``~e_7, ~e_8`` and ``~e_2, ~e_3`` both become
    ``~e_0, ~e_1`` — identical graphs for identical requests."""
    names = set()
    _collect_fresh_edges(state, names)
    if not names:
        return state
    ordered = sorted(names, key=lambda n: int(n[len("~e_"):]))
    rename = {old: f"~e_{i}" for i, old in enumerate(ordered)}
    return _rename_edges(state, rename)


def _source_map(state, handlers, model_paths) -> dict:
    """Provenance: map each process's (compile-stable) place path to the draft it came from,
    the handler that resolved it, and whether it came from the ``model`` or from
    ``elaboration``. Built from the pre-bind state, whose addresses still name the drafts."""
    out = {}
    for path, node in _iter_processes_with_paths(state):
        key = ".".join(path)
        draft = _draft_name(node)
        handler = (handlers.get(draft) or {}).get("handler") if draft else None
        source = "model" if key in model_paths else "elaboration"
        out[key] = {"draft": draft, "handler": handler, "source": source}
    return out


def _process_paths(state) -> set:
    return {".".join(path) for path, _ in _iter_processes_with_paths(state)}


def _path_in_graph(graph, wire) -> bool:
    """A wire (a list of keys) resolves to a node in the graph."""
    if not isinstance(wire, (list, tuple)):
        return False
    node = graph
    for key in wire:
        if isinstance(node, dict) and key in node:
            node = node[key]
        else:
            return False
    return True


def _invalid_open_paths(graph, open_interface) -> list:
    bad = []
    for role in ("inputs", "outputs"):
        for name, wire in (open_interface.get(role) or {}).items():
            if not _path_in_graph(graph, wire):
                bad.append((role, name, wire))
    return bad


def _trace(normal_form) -> tuple:
    return tuple(
        {"step": s.step, "rule": s.rule_label, "path": list(s.path)}
        for s in normal_form.trace)


def build(request, core, *, rules=None) -> BuildReceipt:
    """Resolve a BuildRequest to a bound, open native graph through the checked assembly.

    Parse (reject on malformed/unversioned) → optionally elaborate with ``rules`` via the
    checked reducer, canonicalizing any minted edges (block if it does not reach a normal
    form) → bind with the hardened compiler (reject on non-conformance) → validate that each
    declared ``open`` path backs a real store (reject otherwise) → static contract audit
    with the open interface as the composite's bridge, so a declared boundary input is not
    mistaken for an unfed one (reject on an unresolvable address, block on an unsatisfied
    contracted obligation) → resolve. Pure and deterministic: identical inputs give an
    identical graph, and the request is not mutated.
    """
    try:
        req = parse_build_request(request)
    except BuildRequestError as exc:
        version = request.get("pbml_version") if isinstance(request, dict) else None
        return BuildReceipt(REJECTED, None, {}, {}, (), str(exc), version)

    model_paths = _process_paths(req.model)

    # 1. Elaborate (optional) through the checked reducer; canonicalize minted edges.
    state = req.model
    trace: tuple = ()
    if rules:
        nf = reduce_to_normal_form(req.model, rules)
        trace = _trace(nf)
        if nf.stopping not in (QUIESCENCE, NO_MATCH):
            return BuildReceipt(
                BLOCKED, nf.state, {}, req.open_interface, trace,
                f"elaboration did not resolve ({nf.stopping}): {nf.detail}", req.version,
                counterexample=nf.counterexample)
        state = _canonicalize_fresh_edges(nf.state)

    # 2. Bind through the hardened compiler (fail closed on non-conformance).
    try:
        graph = compile_composite(state, req.handlers, core)
    except CompileError as exc:
        return BuildReceipt(
            REJECTED, None, _source_map(state, req.handlers, model_paths),
            req.open_interface, trace, f"binding rejected: {exc}", req.version)

    source_map = _source_map(state, req.handlers, model_paths)

    # 3. The open interface must expose stores that actually exist in the graph.
    bad_open = _invalid_open_paths(graph, req.open_interface)
    if bad_open:
        return BuildReceipt(
            REJECTED, graph, source_map, req.open_interface, trace,
            f"open interface references stores not in the graph: {bad_open}", req.version)

    # 4. Static contract audit; the open interface is the composite's bridge.
    audit_doc = {"state": graph, "bridge": {
        "inputs": req.open_interface.get("inputs") or {},
        "outputs": req.open_interface.get("outputs") or {}}}
    audit = static_audit(audit_doc, core)
    if audit.unresolved_addresses:
        return BuildReceipt(
            REJECTED, graph, source_map, req.open_interface, trace,
            f"unresolved addresses: {list(audit.unresolved_addresses)}", req.version)
    if not audit.wiring_report.ok:
        bad = [(f.get("store"), f.get("outcome"))
               for f in audit.wiring_report.findings if f.get("severity") == "error"]
        return BuildReceipt(
            BLOCKED, graph, source_map, req.open_interface, trace,
            f"static contract audit unsatisfied: {bad}", req.version)

    # 5. Resolved: an open native graph with provenance.
    return BuildReceipt(
        RESOLVED, graph, source_map, req.open_interface, trace,
        "resolved to an open native graph", req.version)
