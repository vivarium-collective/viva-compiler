"""C04a: a versioned Model / BuildRequest parser over the checked native assembly.

A **BuildRequest** is a versioned, declarative document that names a semantic *model*
(draft processes + stores + wiring), the *handlers* that resolve its drafts, an optional
elaboration rule set, and the *open* interface it exposes. :func:`build` resolves it to an
executable native graph using ONLY the checked primitives:

* ``bigraph_schema.normal_form.reduce_to_normal_form`` (C01b) — elaboration, when rules
  are supplied — with its labeled stopping outcome;
* :func:`viva_compiler.compile_composite` (C03a) — the hardened, fail-closed binding;
* ``process_bigraph.contract_static.static_audit`` (C02a) — the static contract check.

It returns a :class:`BuildReceipt` whose status is ``resolved`` / ``blocked`` /
``rejected`` and which carries an **explicit source mapping** from each graph node back to
the request element that produced it. The construction pass is pure data→data: it makes no
hidden Python or LLM calls, and rebuilding the same request is deterministic (the binding
is a pure functor and the reducer is content-canonical).

``blocked`` vs ``rejected``: *rejected* is an invalid request (unknown version, malformed,
a handler that does not conform, an unresolvable address) — fail closed. *blocked* is a
well-formed request the checked assembly could not fully resolve yet (elaboration did not
reach a normal form, or the static contract audit is unsatisfied) — a surfaced
incompleteness, not a guess.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
      graph exposes, so the resulting native graph is reusable (embeddable).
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
    - ``graph``: the executable native graph (``None`` when rejected before binding).
    - ``source_map``: ``{process_place_path: {draft, handler, source}}`` — provenance from
      the graph back to the request.
    - ``open_interface``: the exposed boundary stores, carried through so the graph is
      reusable.
    - ``trace``: the elaboration build steps (empty when no rules were applied).
    - ``detail``: a human-readable reason.
    - ``version``: the request's ``pbml_version`` (``None`` if it never parsed).
    """
    status: str
    graph: Optional[dict]
    source_map: dict
    open_interface: dict
    trace: tuple
    detail: str
    version: Optional[str]

    @property
    def ok(self) -> bool:
        return self.status == RESOLVED


def _source_map(pre_bind_state, handlers) -> dict:
    """Provenance: map each process's (compile-stable) place path to the draft it came
    from and the handler that resolved it. Built from the pre-bind state, whose addresses
    still name the drafts."""
    out = {}
    for path, node in _iter_processes_with_paths(pre_bind_state):
        draft = _draft_name(node)
        handler = (handlers.get(draft) or {}).get("handler") if draft else None
        out[".".join(path)] = {"draft": draft, "handler": handler, "source": "model"}
    return out


def _trace(normal_form) -> tuple:
    return tuple(
        {"step": s.step, "rule": s.rule_label, "path": list(s.path)}
        for s in normal_form.trace)


def build(request, core, *, rules=None) -> BuildReceipt:
    """Resolve a BuildRequest to an executable native graph through the checked assembly.

    Parse (reject on malformed/unversioned) → optionally elaborate with ``rules`` via the
    checked reducer (block if it does not reach a normal form) → bind with the hardened
    compiler (reject on non-conformance) → static contract audit (reject on an
    unresolvable address, block on an unsatisfied obligation) → resolve. The ``open``
    interface is passed to the audit as the composite's bridge, so a declared boundary
    input is not mistaken for an unfed one. Pure and deterministic: identical inputs give
    an identical graph.
    """
    try:
        req = parse_build_request(request)
    except BuildRequestError as exc:
        version = request.get("pbml_version") if isinstance(request, dict) else None
        return BuildReceipt(REJECTED, None, {}, {}, (), str(exc), version)

    # 1. Elaborate (optional) through the checked reducer.
    state = req.model
    trace: tuple = ()
    if rules:
        nf = reduce_to_normal_form(req.model, rules)
        trace = _trace(nf)
        if nf.stopping not in (QUIESCENCE, NO_MATCH):
            return BuildReceipt(
                BLOCKED, nf.state, {}, req.open_interface, trace,
                f"elaboration did not resolve ({nf.stopping}): {nf.detail}", req.version)
        state = nf.state

    # 2. Bind through the hardened compiler (fail closed on non-conformance).
    try:
        graph = compile_composite(state, req.handlers, core)
    except CompileError as exc:
        return BuildReceipt(
            REJECTED, None, _source_map(state, req.handlers), req.open_interface, trace,
            f"binding rejected: {exc}", req.version)

    source_map = _source_map(state, req.handlers)

    # 3. Static contract audit; the open interface is the composite's bridge.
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

    # 4. Resolved: an open native graph with provenance.
    return BuildReceipt(
        RESOLVED, graph, source_map, req.open_interface, trace,
        "resolved to an open native graph", req.version)
