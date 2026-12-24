"""Fail-closed elaboration, binding and native execution (first core vertical slice).

Uses bigraph-schema's native construction operations and process-bigraph's
static document audit. No alternate graph, simulator or arbitrary imports.
Existing Compiler.compile/compile_composite remain unchanged.
"""
from __future__ import annotations
from copy import deepcopy
from dataclasses import dataclass, field
from hashlib import sha256
import inspect
import json
from pathlib import Path

from bigraph_schema.checked import document_digest, checked_normal_form
from bigraph_schema.schema import Site
from bigraph_schema.assembly import contract_of
from process_bigraph import Composite, DraftProcess
from process_bigraph.document_audit import (
    audit_document, audit_runtime_parity, static_signature, wiring_interface,
    qualified_registry_class, iter_edge_nodes, at_path, store_schema, schema_key,
    DocumentAuditError,
)
from viva_compiler.compiler import CompileError


def _path(key):
    if not isinstance(key, str):
        raise CompileError("INVALID_OVERRIDE_PATH: expected absolute slash/dot path")
    result = tuple(key.strip("/").split("/") if "/" in key else key.split("."))
    if not result or any(not v or v == ".." or v.startswith("_") for v in result):
        raise CompileError(f"INVALID_OVERRIDE_PATH: {key}")
    return result


def bind_checked(state, handler_env, core):
    """Strict local binding; exact bidirectional face, explicit overrides.

    Returns native document plus auditable substitutions. Direction-sensitive
    refinements that change native store types require a future explicit
    adapter; this first gate deliberately rejects them.
    """
    original = deepcopy(state)
    out = deepcopy(state)
    trace = []
    applied = set()
    patches = {}
    authorities = {}
    for path, node in iter_edge_nodes(out):
        addr = node.get("address")
        hole = isinstance(addr, Site) or isinstance(addr, dict) and addr.get("_type") == "site"
        if hole:
            site = addr if isinstance(addr, Site) else core.access(addr)
            required = contract_of(core, site)
            if required is None:
                raise CompileError(f"UNSORTED_HOLE: {path}")
            if required.predicates():
                raise CompileError(f"HOLE_PREDICATE_UNSUPPORTED: {path}")
            draft = "/".join(path)
            required_face, required_contract = required.face, required
            signature_label = "site:" + draft
        else:
            cls = qualified_registry_class(core, addr)
            sig = static_signature(core, addr, {} if issubclass(cls, DraftProcess) else node.get("config"))
            draft = sig.address.split(":", 1)[1]
            if not sig.draft:
                if draft in handler_env:
                    raise CompileError(f"NOT_A_DRAFT: {path}")
                continue
            required_face, required_contract = sig.face, sig.contract
            signature_label = sig.address
        if draft not in handler_env:
            raise CompileError(f"UNBOUND_{'HOLE' if hole else 'DRAFT'}: {path} {draft}")
        spec = handler_env[draft]
        if not isinstance(spec, dict) or not set(spec) <= {"handler", "config", "init", "refine"} or "handler" not in spec:
            raise CompileError(f"INVALID_BINDING: {draft}")
        address = f"local:{spec['handler']}"
        config = {**spec.get("config", {}), **(node.get("config") or {})}
        handler = static_signature(core, address, config)
        if handler.draft or node["_type"] != handler.kind:
            raise CompileError(f"INVALID_HANDLER: {address}")
        if hole and required_contract.conditions():
            supplied = handler.contract.conditions() if handler.contract else []
            for condition in required_contract.conditions():
                # Exact condition witness only; general logical refinement is a
                # future explicit obligation, never a silent pass.
                if not any(all(condition.get(k) == c.get(k) for k in ("kind","expr","tol")) for c in supplied):
                    raise CompileError(f"HOLE_CONDITION_UNDISCHARGED: {path}: {condition['expr']}")
        if hole and required_contract.coupling:
            if handler.contract is None:
                raise CompileError(f"HOLE_COUPLING_UNDECLARED: {path}")
            for d, ports in required_contract.coupling.items():
                for port, properties in ports.items():
                    offered = handler.contract.coupling.get(d, {}).get(port,{})
                    if any(offered.get(k) != val for k,val in properties.items()):
                        raise CompileError(f"HOLE_COUPLING_MISMATCH: {path} {d}.{port}")
        for d in ("inputs", "outputs"):
            a, b = required_face[d], handler.face[d]
            if set(a) != set(b):
                raise CompileError(f"PORT_SET_MISMATCH: {path} {d}: {sorted(a)} vs {sorted(b)}")
            if set(a) != set(node.get(d) or {}):
                raise CompileError(f"UNWIRED_SIGNATURE: {path} {d}")
            for port in a:
                if schema_key(core, a[port]) != schema_key(core, b[port]):
                    raise CompileError(f"PORT_TYPE_MISMATCH: {path} {d}.{port}: {a[port]} vs {b[port]}")
        node["address"] = address
        node["config"] = config
        node.pop("_draft", None)
        applied.add(draft)
        authorities[path] = draft
        trace.append({"operation": "bind", "path": list(path), "signature": signature_label,
                      "handler": address, "config": deepcopy(config)})
    if applied != set(handler_env):
        raise CompileError(f"UNUSED_HANDLER: {sorted(set(handler_env)-applied)}")
    # Global overrides have exact store paths, must be wired to the declaring
    # signature, and cannot silently win across handler environments.
    wires = wiring_interface(original)
    for draft, spec in handler_env.items():
        authorized = {store for edge, _, _, store in wires
                      if authorities.get(edge) == draft}
        for op in ("init", "refine"):
            for key, value in spec.get(op, {}).items():
                path = _path(key)
                if path not in authorized:
                    raise CompileError(f"OVERRIDE_SCOPE: {draft} {path}")
                try:
                    schema = store_schema(core, out, path)
                except Exception as exc:
                    raise CompileError(f"UNKNOWN_OVERRIDE: {path}") from exc
                if op == "init":
                    patch = {"_default": value}
                elif isinstance(value, dict) and set(value) <= {"_type", "_default", "_shape", "_data", "_units"}:
                    patch = value
                else:
                    raise CompileError(f"INVALID_REFINEMENT: {path}")
                for k, val in patch.items():
                    key_id = (path, k)
                    if key_id in patches and patches[key_id] != val:
                        raise CompileError(f"CONFLICTING_OVERRIDE: {path} {k}")
                    patches[key_id] = deepcopy(val)
                leaf = at_path(out, path)
                leaf.update(deepcopy(patch))
                # Native type changes are not silently authorized.
                if schema_key(core, schema) != schema_key(core, deepcopy(leaf)):
                    raise CompileError(f"TYPE_REFINEMENT_REQUIRES_ADAPTER: {path}")
                trace.append({"operation": op, "path": list(path), "patch": deepcopy(patch),
                              "authority": draft})
    if wiring_interface(original) != wiring_interface(out):
        raise CompileError("INTERFACE_CHANGED")
    return out, trace


def _provider_fingerprints(core, state):
    """Exact implementation file bytes for registered local providers.

    Identity witness, not sandbox/security attestation or a transitive
    dependency lock. The migration's full Library manifest remains next.
    """
    pins = {}
    for _, node in iter_edge_nodes(state):
        address = node["address"]
        cls = qualified_registry_class(core, address)
        file = inspect.getsourcefile(cls)
        if not file or not Path(file).is_file():
            raise CompileError(f"PROVIDER_UNPINNABLE: {address}; define in a module")
        pins[address] = {"symbol": cls.__module__ + "." + cls.__qualname__,
                         "file_sha256": sha256(Path(file).read_bytes()).hexdigest()}
    return pins


@dataclass(frozen=True)
class Realization:
    id: str
    payload: str  # immutable JSON document + static coupling + provider/source pins

    @property
    def document(self):
        return json.loads(self.payload)["state"]

    @property
    def metadata(self):
        return json.loads(self.payload)


@dataclass
class BuildReceipt:
    status: str
    source_digest: str | None = None
    trace: list = field(default_factory=list)
    findings: list = field(default_factory=list)
    realization_id: str | None = None


@dataclass
class BuildResult:
    receipt: BuildReceipt
    realization: Realization | None = None


def build(state, handler_env, core, *, rules=(), abstract_types=(), max_steps=100,
          store_semantics=None, source_pins=None, require_contract=True):
    """Model -> native elaboration -> checked binding -> audit -> realization.

    No instance creation and no partial realization on failure. Trusted
    registered provider functions may compute static signatures.
    """
    receipt = BuildReceipt("blocked")
    try:
        receipt.source_digest = document_digest(state)
        lowered, reactions = checked_normal_form(state, tuple(rules), abstract_types=abstract_types,
                                                  max_steps=max_steps)
        receipt.trace.extend({"operation": "rewrite", **event} for event in reactions)
        bound, bindings = bind_checked(lowered, handler_env, core)
        receipt.trace.extend(bindings)
        audit = audit_document(core, bound, require_contract=require_contract,
                               store_semantics=store_semantics)
        receipt.findings = audit.findings
        if not audit.ok:
            return BuildResult(receipt)
        metadata = {"format": "native-realization/v0.1", "state": bound,
                    "store_semantics": [[list(k), v] for k, v in sorted((store_semantics or {}).items())],
                    "providers": _provider_fingerprints(core, bound),
                    "source_pins": source_pins or {}, "require_contract": require_contract}
        payload = json.dumps(metadata, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        real_id = document_digest(metadata)
        receipt.status = "realized"
        receipt.realization_id = real_id
        return BuildResult(receipt, Realization(real_id, payload))
    except Exception as exc:
        receipt.findings.append({"code": getattr(exc, "code", str(exc).split(":")[0]),
                                 "path": [], "severity": "error", "message": str(exc)})
        return BuildResult(receipt)


@dataclass(frozen=True)
class ExecutionPlan:
    realization_id: str
    scheduler: str = "scan"
    target: str = "python"
    time_precision: int = 9
    contract_mode: str = "enforce"


def plan(realization, *, scheduler="scan", contract_mode="enforce"):
    if scheduler not in {"scan", "heap"}:
        raise CompileError(f"UNSUPPORTED_SCHEDULER: {scheduler}")
    if contract_mode not in {"off", "observe", "enforce"}:
        raise CompileError(f"UNSUPPORTED_CONTRACT_MODE: {contract_mode}")
    return ExecutionPlan(realization.id, scheduler, contract_mode=contract_mode)


def materialize(realization, execution, core):
    """Only runtime boundary: build real Process Bigraph Composite and check parity."""
    metadata = realization.metadata
    if execution.realization_id != realization.id or document_digest(metadata) != realization.id:
        raise CompileError("REALIZATION_ID_MISMATCH")
    if execution.target != "python" or execution.scheduler not in {"scan", "heap"}:
        raise CompileError("UNSUPPORTED_EXECUTION_PLAN")
    state = metadata["state"]
    if metadata["providers"] != _provider_fingerprints(core, state):
        raise CompileError("PROVIDER_CHANGED")
    audit = audit_document(core, state, require_contract=metadata["require_contract"],
                           store_semantics={tuple(k): v for k, v in metadata["store_semantics"]})
    if not audit.ok:
        raise CompileError(f"STATIC_REAUDIT_FAILED: {audit.findings}")
    composite = Composite({"state": state, "scheduler": execution.scheduler,
                           "global_time_precision": execution.time_precision}, core=core)
    audit_runtime_parity(core, audit, composite)
    from process_bigraph.contract_runtime import ContractEnforcer
    if execution.contract_mode not in {"off", "observe", "enforce"}:
        raise CompileError("UNSUPPORTED_CONTRACT_MODE")
    composite._contract_mode = execution.contract_mode
    composite._contract_enforcer = ContractEnforcer(execution.contract_mode)
    return composite
