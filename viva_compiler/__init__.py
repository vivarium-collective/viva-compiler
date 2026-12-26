"""viva-compiler — a semantic→executable compiler for process-bigraph.

Compile a composite of *draft processes* (typed-port effect signatures) into an
executable composite by installing a conforming ``Process`` *handler* for each,
while preserving the place-graph and every wire. Domain-agnostic: handlers, draft
composites, and any ontology are the caller's.

Public API
----------
* :class:`Compiler` — the ergonomic object API.
* :func:`compile_composite` — the functor ``⟦C⟧_H`` (functional API).
* :func:`check_conformance` / :func:`check_wiring_conformance` — the ``H ⊢ S`` judgment.
* :func:`signature_of`, :func:`interface_of`, :func:`is_rewrite`.
* :class:`Signature`, :class:`ConformanceReport`, :class:`CompileError`.
* :func:`default_type_compatible` — the default type check; pass your own via
  ``type_compatible=`` to widen it (e.g. ontology-aware).
* :class:`RewriteHandler` — base marker for event-driven rewrite handlers.
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from .compiler import (
    Compiler,
    CompileError,
    ConformanceReport,
    IntrospectionError,
    Signature,
    check_conformance,
    check_wiring_conformance,
    compile_composite,
    default_type_compatible,
    interface_of,
    is_rewrite,
    signature_of,
)
from .build_request import (
    BLOCKED,
    REJECTED,
    RESOLVED,
    SUPPORTED_VERSIONS,
    BuildPin,
    BuildReceipt,
    BuildRequest,
    BuildRequestError,
    DriftReport,
    build,
    check_drift,
    parse_build_request,
)
from .model_frontend import (
    SUPPORTED_MODEL_VERSIONS,
    LoadedModel,
    PBMLModelError,
    build_model,
    load_model,
)
from .reactions import ReactionRule, reaction_step_node, run_reactions
from .rewrite import RewriteHandler

__all__ = [
    "Compiler",
    "CompileError",
    "ConformanceReport",
    "IntrospectionError",
    "Signature",
    "RewriteHandler",
    "ReactionRule",
    "reaction_step_node",
    "run_reactions",
    "build",
    "parse_build_request",
    "check_drift",
    "BuildRequest",
    "BuildReceipt",
    "BuildRequestError",
    "BuildPin",
    "DriftReport",
    "load_model",
    "build_model",
    "LoadedModel",
    "PBMLModelError",
    "SUPPORTED_MODEL_VERSIONS",
    "SUPPORTED_VERSIONS",
    "RESOLVED",
    "BLOCKED",
    "REJECTED",
    "check_conformance",
    "check_wiring_conformance",
    "compile_composite",
    "default_type_compatible",
    "interface_of",
    "is_rewrite",
    "signature_of",
]

try:
    __version__ = version("viva-compiler")
except PackageNotFoundError:  # editable/source checkout without metadata
    __version__ = "0.0.0+unknown"
