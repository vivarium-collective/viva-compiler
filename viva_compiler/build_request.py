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

import hashlib
import json
import re
from dataclasses import dataclass
from importlib import metadata as _ilmd
from typing import Optional

from bigraph_schema.normal_form import (
    NO_MATCH, QUIESCENCE, reduce_to_normal_form,
)
from process_bigraph.contract_static import static_audit

from .compiler import (
    CompileError, _draft_name, _is_draft, _iter_processes_with_paths, compile_composite,
)

SUPPORTED_VERSIONS = frozenset({"0.1"})

#: The packages whose versions a build is pinned against (dependency-drift surface).
_PINNED_PACKAGES = ("bigraph-schema", "process-bigraph", "viva-compiler")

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


# ── serialization + build pin (the realization interface, C04-C05) ─────────────

def _jsonify(obj):
    """Recursively coerce to a JSON-safe value: tuples become lists, dict keys become
    strings, scalars pass through, and any other object becomes its ``repr()`` (so the
    result is always serializable). This is a canonical, lossy-by-design normalization —
    a receipt is normalized to this form at construction, so it then round-trips through
    JSON object-equal; tuple-vs-list identity is NOT preserved by design."""
    if isinstance(obj, dict):
        return {str(k): _jsonify(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonify(x) for x in obj]
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    return repr(obj)


def _canonical_json(obj) -> str:
    return json.dumps(_jsonify(obj), sort_keys=True, separators=(",", ":"), default=str)


def _digest(obj) -> str:
    return hashlib.sha256(_canonical_json(obj).encode("utf-8")).hexdigest()


def _rules_digest(rules) -> str:
    """A content digest over the elaboration rule set. Rules are code objects; we hash a
    stable structural view (label + redex/reactum/instantiation/rate reprs)."""
    if not rules:
        return _digest([])
    return _digest([
        {"label": getattr(r, "label", None),
         "redex": repr(getattr(r, "redex", None)),
         "reactum": repr(getattr(r, "reactum", None)),
         "instantiation": repr(getattr(r, "instantiation", None)),
         "rate": repr(getattr(r, "rate", None))}
        for r in rules])


def _class_identity(core, name) -> Optional[str]:
    cls = core.link_registry.get(name) if (core is not None and name) else None
    return f"{cls.__module__}:{cls.__qualname__}" if cls is not None else None


def _dependency_identities(model, handlers, core) -> dict:
    """Map every registered class a rebuild would bind — the dependency/authorization
    surface — to its identity (``module:qualname``). Two kinds are pinned: each draft's
    handler (``handler:<draft>``), and each *directly-addressed* ``local:<X>`` process node
    in the model that is not itself a draft (``address:<path>:<X>``). If any such name later
    resolves to a different class (re-registration), the identity changes and drift is
    caught. Computed from the request alone, so :func:`check_drift` needs no rebuild.

    Scope: a process class a rule *mints* at an address not in ``handlers`` is covered only
    through ``rules_digest`` (the rule text), not by class identity — a documented gap."""
    out = {}
    for draft, spec in (handlers or {}).items():
        name = (spec or {}).get("handler") if isinstance(spec, dict) else None
        out[f"handler:{draft}"] = _class_identity(core, name)
    for path, node in _iter_processes_with_paths(model):
        addr = str(node.get("address", ""))
        if addr.startswith("local:"):
            name = addr.split(":", 1)[1]
            if core is not None and not _is_draft(name, core):
                out[f"address:{'.'.join(path)}:{name}"] = _class_identity(core, name)
    return out


def _tool_versions() -> dict:
    out = {}
    for pkg in _PINNED_PACKAGES:
        try:
            out[pkg] = _ilmd.version(pkg)
        except _ilmd.PackageNotFoundError:
            out[pkg] = None
    return out


@dataclass(frozen=True)
class BuildPin:
    """The content fingerprint a build is pinned to — the inputs and dependencies that
    determine the realization. Comparing a stored pin against a fresh one catches
    *dependency / authorization drift* (:func:`check_drift`) without re-running the build;
    ``graph_digest`` additionally fingerprints the deterministic output for rebuild checks.

    - ``pbml_version``: the request's version.
    - ``request_digest``: sha256 over the canonical ``{model, handlers, open}``.
    - ``rules_digest``: sha256 over the elaboration rule set.
    - ``dependency_identities``: ``{key: "module:qualname"}`` for each class the build binds
      — draft handlers and directly-addressed process nodes (see :func:`_dependency_identities`).
    - ``tool_versions``: the pinned packages' installed versions.
    - ``graph_digest``: sha256 over the built graph (``None`` if nothing was built).
    """
    pbml_version: Optional[str]
    request_digest: str
    rules_digest: str
    dependency_identities: dict
    tool_versions: dict
    graph_digest: Optional[str]

    def to_dict(self) -> dict:
        return _jsonify({
            "pbml_version": self.pbml_version,
            "request_digest": self.request_digest,
            "rules_digest": self.rules_digest,
            "dependency_identities": self.dependency_identities,
            "tool_versions": self.tool_versions,
            "graph_digest": self.graph_digest,
        })

    @classmethod
    def from_dict(cls, d: dict) -> "BuildPin":
        return cls(
            pbml_version=d.get("pbml_version"),
            request_digest=d["request_digest"],
            rules_digest=d["rules_digest"],
            dependency_identities=d.get("dependency_identities") or {},
            tool_versions=d.get("tool_versions") or {},
            graph_digest=d.get("graph_digest"))


def _compute_pin(req, rules, graph, core) -> BuildPin:
    return BuildPin(
        pbml_version=req.version,
        request_digest=_digest(
            {"model": req.model, "handlers": req.handlers, "open": req.open_interface}),
        rules_digest=_rules_digest(rules),
        dependency_identities=_dependency_identities(req.model, req.handlers, core),
        tool_versions=_tool_versions(),
        graph_digest=_digest(graph) if graph is not None else None)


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
    - ``pin``: the build's :class:`BuildPin` fingerprint (``None`` only when the request
      never parsed).
    """
    status: str
    graph: Optional[dict]
    source_map: dict
    open_interface: dict
    trace: tuple
    detail: str
    version: Optional[str]
    counterexample: object = None
    pin: Optional[BuildPin] = None

    @property
    def ok(self) -> bool:
        return self.status == RESOLVED

    def to_dict(self) -> dict:
        """A JSON-safe dict of the whole receipt (every compiler outcome is serializable)."""
        return _jsonify({
            "status": self.status,
            "graph": self.graph,
            "source_map": self.source_map,
            "open_interface": self.open_interface,
            "trace": list(self.trace),
            "detail": self.detail,
            "version": self.version,
            "counterexample": self.counterexample,
            "pin": self.pin.to_dict() if self.pin is not None else None,
        })

    @classmethod
    def from_dict(cls, d: dict) -> "BuildReceipt":
        return cls(
            status=d["status"],
            graph=d.get("graph"),
            source_map=d.get("source_map") or {},
            open_interface=d.get("open_interface") or {},
            trace=tuple(d.get("trace") or ()),
            detail=d.get("detail", ""),
            version=d.get("version"),
            counterexample=d.get("counterexample"),
            pin=BuildPin.from_dict(d["pin"]) if d.get("pin") else None)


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

    def finish(status, graph, source_map, detail, *, counterexample=None, trace=()):
        # Every outcome carries a pin fingerprinting its inputs + dependencies (and the
        # built graph, when there is one), so a realization is a serializable artifact.
        return BuildReceipt(
            status, graph, source_map, req.open_interface, trace, detail, req.version,
            counterexample=counterexample, pin=_compute_pin(req, rules, graph, core))

    # 1. Elaborate (optional) through the checked reducer; canonicalize minted edges so the
    #    pinned graph_digest is stable on EVERY path, blocked included.
    state = req.model
    trace: tuple = ()
    if rules:
        nf = reduce_to_normal_form(req.model, rules)
        trace = _trace(nf)
        state = _canonicalize_fresh_edges(nf.state)
        if nf.stopping not in (QUIESCENCE, NO_MATCH):
            return finish(
                BLOCKED, state, {},
                f"elaboration did not resolve ({nf.stopping}): {nf.detail}",
                counterexample=_jsonify(nf.counterexample), trace=trace)

    # 2. Bind through the hardened compiler (fail closed on non-conformance).
    try:
        graph = compile_composite(state, req.handlers, core)
    except CompileError as exc:
        return finish(
            REJECTED, None, _source_map(state, req.handlers, model_paths),
            f"binding rejected: {exc}", trace=trace)

    source_map = _source_map(state, req.handlers, model_paths)

    # 3. The open interface must expose stores that actually exist in the graph.
    bad_open = _invalid_open_paths(graph, req.open_interface)
    if bad_open:
        return finish(
            REJECTED, graph, source_map,
            f"open interface references stores not in the graph: {bad_open}", trace=trace)

    # 4. Static contract audit; the open interface is the composite's bridge.
    audit_doc = {"state": graph, "bridge": {
        "inputs": req.open_interface.get("inputs") or {},
        "outputs": req.open_interface.get("outputs") or {}}}
    audit = static_audit(audit_doc, core)
    if audit.unresolved_addresses:
        return finish(
            REJECTED, graph, source_map,
            f"unresolved addresses: {list(audit.unresolved_addresses)}", trace=trace)
    if not audit.wiring_report.ok:
        bad = [(f.get("store"), f.get("outcome"))
               for f in audit.wiring_report.findings if f.get("severity") == "error"]
        return finish(
            BLOCKED, graph, source_map,
            f"static contract audit unsatisfied: {bad}", trace=trace)

    # 5. Resolved: an open native graph with provenance.
    return finish(
        RESOLVED, graph, source_map, "resolved to an open native graph", trace=trace)


@dataclass(frozen=True)
class DriftReport:
    """The result of :func:`check_drift`: whether anything a build was pinned to has
    changed, and exactly which fields drifted (``(field, pinned, current)`` triples)."""
    drifted: bool
    changes: tuple

    @property
    def ok(self) -> bool:
        return not self.drifted


def check_drift(pin, request, core, *, rules=None) -> DriftReport:
    """Compare a stored :class:`BuildPin` against the current request, handler registry and
    installed dependencies — *without* rebuilding — and report any drift. Catches a changed
    request, a changed rule set, a bound class (draft handler or directly-addressed process)
    now resolving to a different class (authorization/dependency drift), or a bumped tool
    version. The pin does not store the rules, so pass the SAME ``rules`` the build used, or
    ``rules_digest`` will spuriously differ. ``graph_digest`` is not recomputed here (that
    needs a rebuild); use it to verify a replay reproduces the same graph."""
    if not isinstance(pin, BuildPin):
        pin = BuildPin.from_dict(pin)
    try:
        req = parse_build_request(request)
    except BuildRequestError as exc:
        return DriftReport(True, (("request", "parsed", f"invalid: {exc}"),))
    current = {
        "pbml_version": req.version,
        "request_digest": _digest(
            {"model": req.model, "handlers": req.handlers, "open": req.open_interface}),
        "rules_digest": _rules_digest(rules),
        "dependency_identities": _dependency_identities(req.model, req.handlers, core),
        "tool_versions": _tool_versions(),
    }
    changes = tuple(
        (field, getattr(pin, field), current[field])
        for field in ("pbml_version", "request_digest", "rules_digest",
                      "dependency_identities", "tool_versions")
        if getattr(pin, field) != current[field])
    return DriftReport(bool(changes), changes)
