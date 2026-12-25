"""C04-C05: the build & realization interface — every compiler outcome is a serializable,
pinned artifact, and dependency/authorization drift is caught without rebuilding.

Proves: a BuildReceipt (resolved / blocked / rejected) round-trips losslessly through JSON;
each build carries a BuildPin fingerprint of its inputs + dependencies + output; the pin is
stable across deterministic rebuilds; and check_drift flags a changed request, a handler
name re-bound to a different class (dependency drift), and reports none when nothing moved.
Full-vs-incremental compare is deliberately out of scope (the gate's eventual optimization).
"""
from __future__ import annotations

import json
import warnings

import pytest
from bigraph_schema.assembly import Absent, LinkVar, ReactionRule
from process_bigraph import DraftProcess, Process, allocate_core, draft_process

from viva_compiler import (
    BLOCKED, REJECTED, RESOLVED, BuildPin, BuildReceipt, build, check_drift,
)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")

    @draft_process(name="Cell", inputs={}, outputs={"secretion": "float"}, contract={})
    class Cell(DraftProcess):
        pass


class CellImpl(Process):
    def inputs(self):  return {}
    def outputs(self): return {"secretion": "float"}
    def update(self, state, interval): return {"secretion": 1.0 * interval}


class CellImplV2(Process):                  # same interface, different class identity
    def inputs(self):  return {}
    def outputs(self): return {"secretion": "float"}
    def update(self, state, interval): return {"secretion": 2.0 * interval}


class Direct(Process):                      # a directly-addressed executable (NOT a draft)
    def inputs(self):  return {}
    def outputs(self): return {"secretion": "float"}
    def update(self, state, interval): return {"secretion": 1.0 * interval}


class DirectV2(Process):                     # same interface, different class identity
    def inputs(self):  return {}
    def outputs(self): return {"secretion": "float"}
    def update(self, state, interval): return {"secretion": 9.0 * interval}


def _core(cell_impl=CellImpl, direct=Direct):
    c = allocate_core()
    c.register_link("Cell", Cell)
    c.register_link("CellImpl", cell_impl)
    c.register_link("Direct", direct)
    return c


@pytest.fixture
def core():
    return _core()


def _cell_field_request():
    return {
        "pbml_version": "0.1",
        "model": {
            "field": {"_type": "float", "_default": 0.0},
            "cell": {"_type": "process", "address": "local:Cell", "config": {}, "interval": 1.0,
                     "inputs": {}, "outputs": {"secretion": ["field"]}},
        },
        "handlers": {"Cell": {"handler": "CellImpl"}},
        "open": {"outputs": {"field": ["field"]}},
    }


# ── the pin ───────────────────────────────────────────────────────────────────

def test_resolved_build_carries_a_pin(core):
    receipt = build(_cell_field_request(), core)
    assert receipt.status == RESOLVED
    pin = receipt.pin
    assert isinstance(pin, BuildPin)
    assert pin.pbml_version == "0.1"
    assert pin.request_digest and pin.graph_digest             # content fingerprints present
    assert pin.dependency_identities["handler:Cell"].endswith(":CellImpl")
    assert pin.tool_versions["bigraph-schema"] and pin.tool_versions["process-bigraph"]


def test_pin_is_stable_across_rebuilds(core):
    req = _cell_field_request()
    first = build(req, core)
    second = build(req, core)
    assert first.pin == second.pin                             # incl. graph_digest
    assert first.pin.graph_digest == second.pin.graph_digest


def test_every_outcome_is_pinned(core):
    # rejected (bad version) parses nothing -> no pin; a parsed outcome is always pinned.
    bad_version = dict(_cell_field_request(), pbml_version="9.9")
    assert build(bad_version, core).pin is None
    # a rejected-after-parse outcome (unresolvable address) still carries a pin.
    unresolved = {"pbml_version": "0.1",
                  "model": {"x": {"_type": "process", "address": "remote:NotRegistered",
                                  "config": {}, "interval": 1.0, "inputs": {}, "outputs": {}}},
                  "handlers": {}}
    r = build(unresolved, core)
    assert r.status == REJECTED and isinstance(r.pin, BuildPin)
    assert r.pin.graph_digest is not None                      # a graph was built before audit


# ── serialization (all compiler outcomes serializable) ─────────────────────────

def _roundtrips(receipt):
    # Genuine object-level round-trip: the restored receipt must EQUAL the original (the
    # receipt is normalized to JSON-safe form at construction, so this holds for every
    # status — including the blocked counterexample, whose witness is already list-form).
    restored = BuildReceipt.from_dict(json.loads(json.dumps(receipt.to_dict())))
    return restored == receipt

def test_resolved_receipt_roundtrips_through_json(core):
    assert _roundtrips(build(_cell_field_request(), core))

def test_rejected_receipt_roundtrips_through_json(core):
    assert _roundtrips(build(dict(_cell_field_request(), pbml_version="9.9"), core))

def test_blocked_receipt_with_counterexample_roundtrips(core):
    # the ambiguity counterexample (nested match-key tuples) survives serialization.
    rebuild = ReactionRule(redex={"_type": "cell", "core": {"_type": "a"}},
                           reactum={"_type": "cell", "core": {"_type": "X"}}, label="rebuild")
    flip = ReactionRule(redex={"_type": "a"}, reactum={"_type": "Y"}, label="flip")
    req = {"pbml_version": "0.1", "model": {"cell": {"_type": "cell", "core": {"_type": "a"}}},
           "handlers": {}}
    receipt = build(req, core, rules=[rebuild, flip])
    assert receipt.status == BLOCKED and receipt.counterexample is not None
    assert _roundtrips(receipt)


# ── drift detection ────────────────────────────────────────────────────────────

def test_no_drift_when_nothing_changed(core):
    req = _cell_field_request()
    receipt = build(req, core)
    report = check_drift(receipt.pin, req, core)
    assert report.ok and not report.drifted and report.changes == ()


def test_changed_request_is_drift(core):
    req = _cell_field_request()
    receipt = build(req, core)
    moved = dict(req)
    moved["model"] = dict(req["model"],
                          field={"_type": "float", "_default": 5.0})   # different content
    report = check_drift(receipt.pin, moved, core)
    assert report.drifted
    assert any(field == "request_digest" for field, _, _ in report.changes)


def test_handler_rebound_to_different_class_is_dependency_drift():
    req = _cell_field_request()
    receipt = build(req, _core(cell_impl=CellImpl))
    # the same handler NAME now resolves to a different class — pinned identity drifts.
    report = check_drift(receipt.pin, req, _core(cell_impl=CellImplV2))
    assert report.drifted
    field, pinned, current = next(c for c in report.changes if c[0] == "dependency_identities")
    assert pinned["handler:Cell"].endswith(":CellImpl")
    assert current["handler:Cell"].endswith(":CellImplV2")


def test_directly_addressed_class_rebind_is_dependency_drift():
    # A process referenced directly by address (not via a draft handler) is still a pinned
    # dependency: re-registering its class is caught, not silently missed.
    req = {"pbml_version": "0.1",
           "model": {"d": {"_type": "process", "address": "local:Direct", "config": {},
                           "interval": 1.0, "inputs": {}, "outputs": {"secretion": ["field"]}},
                     "field": {"_type": "float", "_default": 0.0}},
           "handlers": {}, "open": {"outputs": {"field": ["field"]}}}
    receipt = build(req, _core(direct=Direct))
    assert receipt.status == RESOLVED
    report = check_drift(receipt.pin, req, _core(direct=DirectV2))
    assert report.drifted
    field, pinned, current = next(c for c in report.changes if c[0] == "dependency_identities")
    assert pinned["address:d:Direct"].endswith(":Direct")
    assert current["address:d:Direct"].endswith(":DirectV2")


def test_pin_stable_for_blocked_elaboration_with_minted_edge(core):
    # A blocked elaboration that first MINTS an edge: without canonicalizing the minted edge
    # before pinning, graph_digest would differ every rebuild (global counter). It must not.
    mint = ReactionRule(
        redex={"cap": {"_type": "cell_cap"}, "proc": Absent()},
        reactum={"proc": {"_type": "process", "address": "local:Cell", "config": {},
                          "interval": 1.0, "inputs": {}, "outputs": {"secretion": LinkVar("e")}}},
        label="mint")
    rebuild = ReactionRule(redex={"_type": "cell", "core": {"_type": "a"}},
                           reactum={"_type": "cell", "core": {"_type": "X"}}, label="rebuild")
    flip = ReactionRule(redex={"_type": "a"}, reactum={"_type": "Y"}, label="flip")
    req = {"pbml_version": "0.1",
           "model": {"cap": {"_type": "cell_cap"}, "cell": {"_type": "cell", "core": {"_type": "a"}}},
           "handlers": {}}
    rules = [mint, rebuild, flip]
    first = build(req, core, rules=rules)
    build(req, core, rules=rules)              # advance the global edge counter
    second = build(req, core, rules=rules)
    assert first.status == BLOCKED
    assert first.pin.graph_digest == second.pin.graph_digest
    assert first.pin == second.pin


def test_check_drift_accepts_a_serialized_pin(core):
    req = _cell_field_request()
    receipt = build(req, core)
    pin_dict = json.loads(json.dumps(receipt.pin.to_dict()))     # pin survived a round-trip
    report = check_drift(pin_dict, req, core)
    assert report.ok
