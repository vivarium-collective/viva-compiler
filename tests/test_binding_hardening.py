"""C03a: harden the binding stage — fail-closed introspection, wire-pair identity,
strict required-handler resolution, and exact override path / conflict validation.

Each hardening is proven with the case it now rejects (the incorrect model) and, where
relevant, the admissible case it still accepts unchanged. Acceptance coverage: wire-set
aliasing, missing handlers, introspection errors, unknown/conflicting override paths,
nested scopes, and config-dependent contracts; legacy fixtures keep binding (test_compiler).
"""
from __future__ import annotations

import warnings

import pytest
from process_bigraph import DraftProcess, Process, allocate_core, draft_process

from viva_compiler import (
    CompileError, IntrospectionError,
    check_conformance, compile_composite, interface_of, signature_of,
)

with warnings.catch_warnings():            # DraftProcess is deprecated upstream; the
    warnings.simplefilter("ignore")        # binding stage under test still targets it.

    @draft_process(name="Widget", inputs={"x": "float"}, outputs={"y": "float"}, contract={})
    class Widget(DraftProcess):
        pass

    @draft_process(name="Nested", inputs={"x": "float"}, outputs={"y": "float"}, contract={})
    class Nested(DraftProcess):
        pass


class Doubler(Process):
    def inputs(self):  return {"x": "float"}
    def outputs(self): return {"y": "float"}
    def update(self, state, interval): return {"y": state["x"] * 2 * interval}


class BrokenPorts(Process):                 # introspection raises -> must fail closed
    def inputs(self):  raise RuntimeError("cannot introspect ports")
    def outputs(self): return {"y": "float"}
    def update(self, state, interval): return {}


class ConfigDepContract(Process):           # contract only knowable once configured
    def inputs(self):  return {"x": "float"}
    def outputs(self): return {"y": "float"}
    def update(self, state, interval): return {"y": state["x"] * interval}

    @property
    def contract(self):
        raise RuntimeError("contract is config-dependent; resolved only at runtime")


@pytest.fixture
def core():
    c = allocate_core()
    for name, cls in [("Widget", Widget), ("Nested", Nested), ("Doubler", Doubler),
                      ("BrokenPorts", BrokenPorts), ("ConfigDepContract", ConfigDepContract)]:
        c.register_link(name, cls)
    return c


def _widget_composite():
    return {
        "x": {"_type": "float", "_default": 1.0},
        "y": {"_type": "float", "_default": 0.0},
        "widget": {"_type": "process", "address": "local:Widget", "config": {}, "interval": 1.0,
                   "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}},
    }


# ── fail-closed introspection ─────────────────────────────────────────────────

def test_introspection_error_fails_closed_not_empty_interface(core):
    # The incorrect model: a handler whose ports cannot be introspected must NOT be
    # treated as an empty (trivially-conforming) interface.
    with pytest.raises(IntrospectionError):
        signature_of(core, "BrokenPorts")
    with pytest.raises(CompileError):          # IntrospectionError is a CompileError
        compile_composite(_widget_composite(), {"Widget": {"handler": "BrokenPorts"}}, core)


def test_conforming_handler_still_binds(core):
    assert check_conformance(core, "Widget", "Doubler").ok
    ex = compile_composite(_widget_composite(), {"Widget": {"handler": "Doubler"}}, core)
    assert ex["widget"]["address"] == "local:Doubler"


# ── strict required-handler resolution ────────────────────────────────────────

def test_unbound_draft_is_rejected(core):
    # The incorrect model: a draft process with no handler would silently survive into
    # the executable (it has no dynamics). Strict resolution rejects it.
    with pytest.raises(CompileError, match="no handler"):
        compile_composite(_widget_composite(), {}, core)


def test_unregistered_handler_is_rejected(core):
    with pytest.raises(CompileError, match="not registered"):
        compile_composite(_widget_composite(), {"Widget": {"handler": "Ghost"}}, core)


def test_already_executable_node_is_left_untouched(core):
    # A non-draft process node (not a DraftProcess) with no handler is NOT an error.
    sem = {
        "x": {"_type": "float", "_default": 1.0},
        "y": {"_type": "float", "_default": 0.0},
        "proc": {"_type": "process", "address": "local:Doubler", "config": {}, "interval": 1.0,
                 "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}},
    }
    ex = compile_composite(sem, {}, core)      # Doubler is already a handler
    assert ex["proc"]["address"] == "local:Doubler"


# ── wire-pair identity (aliasing) ─────────────────────────────────────────────

def test_interface_distinguishes_aliased_wires(core):
    # Two processes wiring the SAME port name to the SAME store path: the flattened
    # port/path sets collapse them, so a dropped duplicate wire would be invisible. The
    # per-wire identity in `wires` keeps them distinct.
    one = {"s": {"_type": "float", "_default": 0.0},
           "p1": {"_type": "process", "address": "local:Doubler", "config": {}, "interval": 1.0,
                  "inputs": {"x": ["s"]}, "outputs": {"y": ["s"]}}}
    two = dict(one)
    two["p2"] = {"_type": "process", "address": "local:Doubler", "config": {}, "interval": 1.0,
                 "inputs": {"x": ["s"]}, "outputs": {"y": ["s"]}}
    if_one, if_two = interface_of(one), interface_of(two)
    # Flattened sets cannot tell them apart...
    assert if_one["ports"] == if_two["ports"]
    assert if_one["wired_store_paths"] == if_two["wired_store_paths"]
    # ...but the exact wire identities do.
    assert if_one["wires"] != if_two["wires"]
    assert len(if_two["wires"]) == len(if_one["wires"]) + 2


def test_interface_preserved_includes_wire_identity(core):
    sem = _widget_composite()
    ex = compile_composite(sem, {"Widget": {"handler": "Doubler"}}, core)
    assert interface_of(ex) == interface_of(sem)   # wires + flattened sets all identical


# ── exact override path / conflict validation ─────────────────────────────────

def test_unknown_override_path_is_rejected(core):
    with pytest.raises(CompileError, match="does not resolve"):
        compile_composite(_widget_composite(),
                          {"Widget": {"handler": "Doubler", "init": {"nope": 5.0}}}, core)


def test_conflicting_override_paths_are_rejected(core):
    # Two handler specs set the SAME store to DIFFERENT defaults -> conflict, not
    # last-writer-wins.
    env = {"Widget": {"handler": "Doubler", "init": {"x": 2.0}},
           "Nested": {"handler": "Doubler", "init": {"x": 9.0}}}
    sem = _widget_composite()
    sem["nested"] = {"_type": "process", "address": "local:Nested", "config": {}, "interval": 1.0,
                     "inputs": {"x": ["x"]}, "outputs": {"y": ["y"]}}
    with pytest.raises(CompileError, match="conflicting init override"):
        compile_composite(sem, env, core)


def test_agreeing_overrides_and_nested_scope_apply(core):
    # A valid override into a NESTED store applies; two specs agreeing on a path do not
    # conflict.
    sem = {
        "outer": {"inner": {"_type": "float", "_default": 0.0}},
        "y": {"_type": "float", "_default": 0.0},
        "widget": {"_type": "process", "address": "local:Widget", "config": {}, "interval": 1.0,
                   "inputs": {"x": ["outer", "inner"]}, "outputs": {"y": ["y"]}},
    }
    env = {"Widget": {"handler": "Doubler", "init": {"outer.inner": 3.0, "y": 0.0}},
           "Nested": {"handler": "Doubler", "init": {"y": 0.0}}}   # agrees on y
    ex = compile_composite(sem, env, core)
    assert ex["outer"]["inner"]["_default"] == 3.0
    assert ex["widget"]["address"] == "local:Doubler"


def test_override_into_missing_nested_segment_is_rejected(core):
    with pytest.raises(CompileError, match="does not resolve"):
        compile_composite(_widget_composite(),
                          {"Widget": {"handler": "Doubler", "init": {"outer.inner": 3.0}}}, core)


def test_override_onto_branch_store_is_rejected(core):
    # A branch store (a dict of sub-stores, no _type) is a dict, but it is NOT a leaf —
    # injecting a _default into it would be the fail-open this validation closes.
    sem = {
        "outer": {"inner": {"_type": "float", "_default": 0.0}},
        "y": {"_type": "float", "_default": 0.0},
        "widget": {"_type": "process", "address": "local:Widget", "config": {}, "interval": 1.0,
                   "inputs": {"x": ["outer", "inner"]}, "outputs": {"y": ["y"]}},
    }
    with pytest.raises(CompileError, match="store leaf"):
        compile_composite(sem, {"Widget": {"handler": "Doubler", "init": {"outer": 5.0}}}, core)


def test_override_onto_process_node_is_rejected(core):
    # The process node itself is a dict too; an override must not silently land on it.
    with pytest.raises(CompileError, match="store leaf"):
        compile_composite(_widget_composite(),
                          {"Widget": {"handler": "Doubler", "init": {"widget": 5.0}}}, core)


# ── config-dependent contracts ────────────────────────────────────────────────

def test_config_dependent_contract_handler_binds(core):
    # Binding is port-conformance; it must NOT eagerly evaluate a handler's
    # config-dependent contract (that is the runtime/static-audit's job, C02a). A
    # handler whose .contract raises until configured still binds.
    ex = compile_composite(_widget_composite(),
                           {"Widget": {"handler": "ConfigDepContract"}}, core)
    assert ex["widget"]["address"] == "local:ConfigDepContract"
