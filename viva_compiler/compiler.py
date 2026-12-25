"""viva-compiler — compile a semantic (draft-process) composite into an executable one.

The domain-agnostic core of the semantic→executable compiler. It is an algebraic
effect system over process-bigraph:

* a **draft process** is an effect *signature* — typed input/output ports (+ an
  optional behavior contract), with an inert ``update``;
* an executable **Process** is a *handler* for a signature;
* a **handler environment** ``{DraftName: {handler, config, init, refine}}`` assigns
  each signature a handler (with config, initial store values, and declared store
  refinements);
* :func:`compile_composite` (``⟦C⟧_H``) is the functor that swaps each draft node
  for its handler while **preserving the place-graph (stores) and every wire**.

Nothing here is domain-specific. Handlers, draft composites, and any ontology are
supplied by the caller. Type compatibility is a **pluggable hook**
(``type_compatible``) so a workspace can widen it (e.g. ontology-equal types)
without changing this package.

Laws (see the README and tests):
1. **Conformance** — ``⟦C⟧_H`` is defined only if every handler supplies its
   signature's ports with compatible types.
2. **Interface preservation** — ``interface_of(⟦C⟧_H) == interface_of(C)``; only a
   declared ``refine`` may change a leaf's schema.
3. **Executability** — the compiled composite builds and runs; the semantic one is inert.
4. **Handler independence** — two conforming environments give two executables
   sharing one interface.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable, Optional

from process_bigraph import DraftProcess

TypeCompatible = Callable[[object, str, str], bool]


class CompileError(Exception):
    """Raised when a handler environment does not conform to the semantic composite."""


class IntrospectionError(CompileError):
    """Raised when a class's ports cannot be introspected. Fail closed: an
    introspection failure is NOT swallowed into an empty interface, which would let any
    handler trivially "conform" (and any wiring check pass against no ports)."""


_MISSING = object()


def _throwaway(cls):
    try:
        return cls.__new__(cls)
    except Exception:  # noqa: BLE001 - the class-level call is tried first anyway
        return _MISSING


# ── port introspection ────────────────────────────────────────────────────────
def _ports(cls, kind: str) -> dict:
    """A class's ``inputs``/``outputs`` port dict, obtained config-independently.

    Draft processes and workspace handlers declare fixed ports, so we introspect the
    class uninitialised (calling the method with the class as ``self``); fall back to a
    throwaway instance for classes whose ports method reads ``self``.

    Fail closed: if there is no callable port method, or every attempt raises (or returns
    a non-mapping), this raises :class:`IntrospectionError` rather than returning ``{}``.
    A genuinely empty interface is a successful ``{}`` return, not a swallowed error.
    """
    fn = getattr(cls, kind, None)
    if not callable(fn):
        raise IntrospectionError(
            f"{getattr(cls, '__name__', cls)!r} has no callable '{kind}' port method")
    errors = []
    # Try the class-level call first; only build a throwaway instance if it fails, so a
    # class with a side-effecting / expensive __new__ is not constructed on every call.
    try:
        return dict(fn(cls))
    except Exception as exc:  # noqa: BLE001 - recorded; re-raised below if all fail
        errors.append(exc)
    receiver = _throwaway(cls)
    if receiver is not _MISSING:
        try:
            return dict(fn(receiver))
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)
    raise IntrospectionError(
        f"could not introspect '{kind}' ports of {getattr(cls, '__name__', cls)!r}: "
        f"{errors[-1] if errors else 'unknown error'}")


@dataclass
class Signature:
    """The typed interface of a draft process: named input/output ports."""
    name: str
    inputs: dict
    outputs: dict


def signature_of(core, draft_name: str) -> Signature:
    cls = core.link_registry[draft_name]
    return Signature(draft_name, _ports(cls, "inputs"), _ports(cls, "outputs"))


# ── type compatibility (pluggable) ────────────────────────────────────────────
def default_type_compatible(core, sig_t, handler_t) -> bool:
    """A handler port type conforms to a signature port type if they are equal or
    the handler type declares the signature type as a parent (``_inherit``).
    Workspaces can pass a wider hook (e.g. ontology-aware) via ``type_compatible=``.

    Single-level ``_inherit`` is deliberate: bigraph-schema does not support
    multi-level inheritance chains off a primitive (registering ``a <: b <: float``
    raises in ``resolve``), so walking the chain would add complexity for an
    unreachable case. ``core.access`` may return a dict schema (custom types) or a
    dataclass (primitives); both are read defensively."""
    if sig_t == handler_t:
        return True
    try:
        schema = core.access(handler_t)
    except Exception:
        return False
    inherit = schema.get("_inherit") if isinstance(schema, dict) else getattr(schema, "_inherit", None)
    parents = [inherit] if isinstance(inherit, str) else list(inherit or [])
    return sig_t in parents


# ── conformance: the H ⊢ S judgment ───────────────────────────────────────────
@dataclass
class ConformanceReport:
    draft: str
    handler: str
    missing: list = field(default_factory=list)          # (direction, port)
    type_mismatches: list = field(default_factory=list)  # (direction, port, sig_t, handler_t)

    @property
    def ok(self) -> bool:
        return not self.missing and not self.type_mismatches

    def __str__(self) -> str:
        if self.ok:
            return f"{self.handler} ⊢ {self.draft}  ✓"
        parts = [f"{self.handler} ⊬ {self.draft}"]
        for d, p in self.missing:
            parts.append(f"  missing {d} port '{p}'")
        for d, p, st, ht in self.type_mismatches:
            parts.append(f"  {d} port '{p}': signature {st} vs handler {ht}")
        return "\n".join(parts)


def check_conformance(core, draft_name: str, handler_name: str,
                      allow_refine: Optional[set] = None,
                      type_compatible: Optional[TypeCompatible] = None) -> ConformanceReport:
    """A handler conforms iff it supplies every signature port with a compatible
    type. ``allow_refine`` names ports whose type may legitimately differ because
    the environment refines the store they wire to. ``type_compatible`` overrides
    the default equality/subtype check."""
    allow_refine = allow_refine or set()
    tc = type_compatible or default_type_compatible
    sig = signature_of(core, draft_name)
    hcls = core.link_registry[handler_name]
    h_in, h_out = _ports(hcls, "inputs"), _ports(hcls, "outputs")
    rep = ConformanceReport(draft_name, handler_name)
    for direction, sig_ports, h_ports in (("input", sig.inputs, h_in),
                                          ("output", sig.outputs, h_out)):
        for port, sig_t in sig_ports.items():
            if port not in h_ports:
                rep.missing.append((direction, port))
            elif not tc(core, sig_t, h_ports[port]) and port not in allow_refine:
                rep.type_mismatches.append((direction, port, sig_t, h_ports[port]))
    return rep


def is_rewrite(core, handler_name: str) -> bool:
    """A rewrite handler declares itself with a class-level ``REWRITE = True``."""
    cls = core.link_registry.get(handler_name)
    return bool(getattr(cls, "REWRITE", False))


def check_wiring_conformance(core, node: dict, handler_name: str) -> ConformanceReport:
    """Rewrite-handler conformance: the handler's ports must be exactly the ports
    the *node* wires (name-bijection per direction), so the composite builds and
    every wire has a port. The draft's own signature is a placeholder here."""
    hcls = core.link_registry[handler_name]
    h_in, h_out = set(_ports(hcls, "inputs")), set(_ports(hcls, "outputs"))
    n_in = set((node.get("inputs") or {}).keys())
    n_out = set((node.get("outputs") or {}).keys())
    rep = ConformanceReport(_draft_name(node) or "?", handler_name)
    for p in n_in - h_in:
        rep.missing.append(("wired-input", p))
    for p in n_out - h_out:
        rep.missing.append(("wired-output", p))
    for p in h_in - n_in:
        rep.missing.append(("handler-input-not-wired", p))
    for p in h_out - n_out:
        rep.missing.append(("handler-output-not-wired", p))
    return rep


# ── the compile functor ⟦C⟧_H ─────────────────────────────────────────────────
def compile_composite(semantic_state: dict, handler_env: dict, core,
                      type_compatible: Optional[TypeCompatible] = None) -> dict:
    """Return the executable state for ``semantic_state`` under ``handler_env``.

    Deep-copies the state; for each process node whose draft is handled, checks
    conformance (rewrite handlers against wiring, others against the signature),
    rewrites the node's ``address`` to the handler and merges its ``config``, then
    applies the environment's declared ``init``/``refine`` store overrides. Stores
    and wires are otherwise untouched. Raises :class:`CompileError` on
    non-conformance.
    """
    out = deepcopy(semantic_state)
    refine_ports_by_draft = _refined_ports(semantic_state, handler_env)

    def walk(node):
        if not isinstance(node, dict):
            return
        for val in node.values():
            if not isinstance(val, dict):
                continue
            if val.get("_type") == "process":
                _compile_node(val, handler_env, core, refine_ports_by_draft, type_compatible)
            elif "_type" not in val:
                walk(val)

    walk(out)
    _apply_store_overrides(out, handler_env)
    return out


def _draft_name(node: dict) -> Optional[str]:
    addr = str(node.get("address", ""))
    return addr.split(":")[-1] if addr.startswith("local:") else None


def _is_draft(name, core) -> bool:
    """True iff ``name`` resolves to a :class:`DraftProcess` subclass — a draft that
    REQUIRES a handler, as opposed to an already-executable ``Process``."""
    if name is None or core is None:
        return False
    cls = core.link_registry.get(name)
    return isinstance(cls, type) and issubclass(cls, DraftProcess)


def _compile_node(node, handler_env, core, refine_ports_by_draft, type_compatible) -> None:
    draft = _draft_name(node)
    if draft is None or draft not in handler_env:
        # Strict required-handler resolution: a draft process left unbound is a hard
        # error (it has no dynamics and would silently survive into the executable),
        # whereas an already-executable node is legitimately left untouched. This fires
        # for a node that resolves to a registered DraftProcess; a `local:` address that
        # resolves to nothing (or a non-`local:` draft) is left for Composite build to
        # reject on the unresolvable address, rather than guessed at here.
        if _is_draft(draft, core):
            raise CompileError(
                f"draft process '{draft}' has no handler in the environment "
                f"(strict required-handler resolution)")
        return
    spec = handler_env[draft]
    handler = spec["handler"]
    if core is not None and core.link_registry.get(handler) is None:
        raise CompileError(
            f"handler '{handler}' for draft '{draft}' is not registered in the core")
    if is_rewrite(core, handler):
        rep = check_wiring_conformance(core, node, handler)
    else:
        rep = check_conformance(core, draft, handler,
                                allow_refine=refine_ports_by_draft.get(draft, set()),
                                type_compatible=type_compatible)
    if not rep.ok:
        raise CompileError(str(rep))
    node["address"] = f"local:{handler}"
    node["config"] = {**spec.get("config", {}), **(node.get("config") or {})}
    node.pop("_draft", None)


def _refined_ports(semantic_state, handler_env) -> dict:
    """Map draft name → set of its port names whose wired store is refined."""
    refined_paths = {tuple(p.split("."))
                     for spec in handler_env.values()
                     for p in (spec.get("refine") or {})}
    out: dict = {}
    for node in _iter_processes(semantic_state):
        draft = _draft_name(node)
        if draft is None or draft not in handler_env:
            continue
        ports = set()
        for wiring in (node.get("inputs") or {}), (node.get("outputs") or {}):
            for port, path in wiring.items():
                if tuple(path) in refined_paths:
                    ports.add(port)
        if ports:
            out[draft] = ports
    return out


def _iter_processes(state):
    for _path, node in _iter_processes_with_paths(state):
        yield node


def _iter_processes_with_paths(state, prefix=()):
    """Yield ``(place_path, process_node)`` for every process in the tree. The place
    path is stable across compilation (only a node's address/config change), so it is a
    reliable identity for a wire's owning process."""
    if not isinstance(state, dict):
        return
    for key, val in state.items():
        if not isinstance(val, dict):
            continue
        path = prefix + (key,)
        if val.get("_type") == "process":
            yield path, val
        elif "_type" not in val:
            yield from _iter_processes_with_paths(val, path)


def _apply_store_overrides(state, handler_env) -> None:
    # NOTE: process-bigraph's realize initialises a typed leaf from ``_default``, NOT
    # ``_value``. So an ``init`` override sets ``_default`` to take effect at build.
    #
    # Validated, not best-effort: every override path must resolve to an existing store
    # leaf (an unknown path fails closed in _set_leaf), and two specs must not set the
    # SAME leaf aspect to DIFFERENT payloads — that is a conflict, not a last-writer-wins
    # merge. ``init`` (patches ``_default``) and ``refine`` (patches the schema) are
    # distinct aspects, so they do not conflict with each other on one path.
    seen: dict = {}   # (path, kind) -> (payload, draft)
    for draft, spec in handler_env.items():
        overrides = [("init", p, {"_default": v}, v) for p, v in (spec.get("init") or {}).items()]
        overrides += [("refine", p, s, s) for p, s in (spec.get("refine") or {}).items()]
        for kind, path, patch, payload in overrides:
            prev = seen.get((path, kind))
            if prev is not None and prev[0] != payload:
                raise CompileError(
                    f"conflicting {kind} override for store '{path}': handler for "
                    f"'{draft}' sets {payload!r}, but '{prev[1]}' already set {prev[0]!r}")
            seen[(path, kind)] = (payload, draft)
            _set_leaf(state, path.split("."), patch, path)


def _set_leaf(state, path, patch, path_str=None) -> None:
    path_str = path_str if path_str is not None else ".".join(path)
    node = state
    for key in path[:-1]:
        nxt = node.get(key) if isinstance(node, dict) else None
        if not isinstance(nxt, dict):
            raise CompileError(
                f"override path '{path_str}' does not resolve: no store at segment "
                f"'{key}' (strict override-path validation)")
        node = nxt
    leaf = node.get(path[-1]) if isinstance(node, dict) else None
    # A store leaf is a TYPED store (has ``_type``) that is not a process edge. A branch
    # store (a dict of sub-stores, no ``_type``) and a process node are also dicts, so an
    # ``isinstance(dict)`` check alone would inject a spurious ``_default`` into them —
    # exactly the fail-open this validation closes.
    if not (isinstance(leaf, dict) and "_type" in leaf and leaf.get("_type") != "process"):
        raise CompileError(
            f"override path '{path_str}' does not resolve to a store leaf "
            f"(a typed, non-process store); strict override-path validation")
    if not isinstance(patch, dict):
        raise CompileError(
            f"override at '{path_str}' must be a mapping, got {type(patch).__name__} "
            f"(strict override validation)")
    leaf.update(patch)


# ── interface (law #2) ─────────────────────────────────────────────────────────
def interface_of(state: dict) -> dict:
    """The EXTERNAL interface, with exact wire-pair identity.

    ``ports`` and ``wired_store_paths`` are the flattened name/path sets (kept for
    compatibility). ``wires`` is the precise set of
    ``(process_place_path, direction, port, store_path)`` tuples: it preserves the
    identity of EACH wire, so two wires that alias the same port name or the same store
    path cannot mask a dropped or duplicated wire the flattened sets would silently
    collapse. Compilation must leave this whole structure identical (schemas may differ
    only at declared refine paths)."""
    ports, wired, wires = set(), set(), set()
    for proc_path, node in _iter_processes_with_paths(state):
        for direction, wiring in (("input", node.get("inputs") or {}),
                                  ("output", node.get("outputs") or {})):
            for port, path in wiring.items():
                ports.add(port)
                wired.add(tuple(path))
                wires.add((proc_path, direction, port, tuple(path)))
    return {"ports": ports, "wired_store_paths": wired, "wires": frozenset(wires)}


# ── ergonomic object API ───────────────────────────────────────────────────────
class Compiler:
    """A compiler bound to a core (and an optional type-compatibility hook).

    Example::

        compiler = Compiler(core, type_compatible=my_ontology_hook)
        executable = compiler.compile(semantic_state, handler_env)
        assert compiler.interface_of(executable) == compiler.interface_of(semantic_state)
    """

    def __init__(self, core, type_compatible: Optional[TypeCompatible] = None):
        self.core = core
        self.type_compatible = type_compatible

    def signature(self, draft_name: str) -> Signature:
        return signature_of(self.core, draft_name)

    def conformance(self, draft_name: str, handler_name: str,
                    allow_refine: Optional[set] = None) -> ConformanceReport:
        return check_conformance(self.core, draft_name, handler_name,
                                 allow_refine=allow_refine,
                                 type_compatible=self.type_compatible)

    def is_rewrite(self, handler_name: str) -> bool:
        return is_rewrite(self.core, handler_name)

    def compile(self, semantic_state: dict, handler_env: dict) -> dict:
        return compile_composite(semantic_state, handler_env, self.core,
                                 type_compatible=self.type_compatible)

    @staticmethod
    def interface_of(state: dict) -> dict:
        return interface_of(state)
