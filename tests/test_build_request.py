"""C04a: a versioned Model/BuildRequest parser over the checked native assembly.

Proves: a BuildRequest resolves to an open native graph with an explicit source mapping
and a BuildReceipt (resolved/blocked/rejected); rebuilds are deterministic and the request
is not mutated (pure construction); and each failure mode is surfaced, not guessed — an
unsupported version, a malformed request, a non-conforming / unbound handler (rejected),
and an elaboration that cannot resolve (blocked). The first fixture is one reusable open
cell/field graph. Elaboration exercises the C01b reducer; binding the C03a compiler;
the contract check the C02a static audit.
"""
from __future__ import annotations

import copy
import warnings

import pytest
from bigraph_schema.assembly import Absent, LinkVar, ReactionRule
from bigraph_schema.contract import ProcessContract, requires
from process_bigraph import DraftProcess, Process, allocate_core, draft_process

from viva_compiler import (
    BLOCKED, REJECTED, RESOLVED, BuildRequest, BuildRequestError,
    build, parse_build_request,
)

with warnings.catch_warnings():
    warnings.simplefilter("ignore")

    @draft_process(name="Cell", inputs={}, outputs={"secretion": "float"}, contract={})
    class Cell(DraftProcess):
        pass

    @draft_process(name="Eater", inputs={"nutrient": "float"}, outputs={}, contract={})
    class Eater(DraftProcess):
        pass


class CellImpl(Process):
    def inputs(self):  return {}
    def outputs(self): return {"secretion": "float"}
    def update(self, state, interval): return {"secretion": 1.0 * interval}


class NoOutput(Process):                    # does not supply the 'secretion' output
    def inputs(self):  return {}
    def outputs(self): return {}
    def update(self, state, interval): return {}


# A process that REQUIRES its input (a semantic contract the static audit can check).
_EATER_CONTRACT = requires(
    ProcessContract(face={"inputs": {"nutrient": "float"}, "outputs": {}}),
    "inputs.nutrient >= 0")


class EaterImpl(Process):
    contract = _EATER_CONTRACT
    def inputs(self):  return {"nutrient": "float"}
    def outputs(self): return {}
    def interface(self): return {"inputs": {"nutrient": "float"}, "outputs": {}}
    def update(self, state, interval): return {}


@pytest.fixture
def core():
    c = allocate_core()
    for name, cls in [("Cell", Cell), ("CellImpl", CellImpl), ("NoOutput", NoOutput),
                      ("Eater", Eater), ("EaterImpl", EaterImpl)]:
        c.register_link(name, cls)
    return c


def _cell_field_request(handler="CellImpl"):
    # One reusable OPEN cell/field graph: a cell secretes into a field store that is
    # exposed as the graph's open boundary (so it can be embedded/reused).
    return {
        "pbml_version": "0.1",
        "model": {
            "field": {"_type": "float", "_default": 0.0},
            "cell": {"_type": "process", "address": "local:Cell", "config": {}, "interval": 1.0,
                     "inputs": {}, "outputs": {"secretion": ["field"]}},
        },
        "handlers": {"Cell": {"handler": handler}},
        "open": {"outputs": {"field": ["field"]}},
    }


# ── resolve ───────────────────────────────────────────────────────────────────

def test_open_cell_field_graph_resolves_with_source_mapping(core):
    receipt = build(_cell_field_request(), core)
    assert receipt.status == RESOLVED and receipt.ok
    assert receipt.graph["cell"]["address"] == "local:CellImpl"   # bound
    assert receipt.graph["field"]["_type"] == "float"             # store preserved
    assert receipt.open_interface == {"outputs": {"field": ["field"]}}
    # explicit source mapping from the graph back to the request.
    assert receipt.source_map["cell"] == {
        "draft": "Cell", "handler": "CellImpl", "source": "model"}


def test_rebuild_is_deterministic(core):
    req = _cell_field_request()
    first = build(req, core)
    second = build(req, core)
    assert first.status == RESOLVED
    assert first.graph == second.graph           # identical native graph
    assert first.source_map == second.source_map


def test_build_does_not_mutate_the_request(core):
    req = _cell_field_request()
    snapshot = copy.deepcopy(req)
    build(req, core)
    assert req == snapshot                        # pure: the request is untouched


# ── reject (invalid request — fail closed) ────────────────────────────────────

def test_unsupported_version_is_rejected(core):
    req = _cell_field_request()
    req["pbml_version"] = "9.9"
    receipt = build(req, core)
    assert receipt.status == REJECTED and not receipt.ok
    assert "pbml_version" in receipt.detail and receipt.graph is None


def test_malformed_request_is_rejected(core):
    receipt = build({"pbml_version": "0.1", "model": "not-a-mapping"}, core)
    assert receipt.status == REJECTED and "model" in receipt.detail


def test_nonconforming_handler_is_rejected(core):
    receipt = build(_cell_field_request(handler="NoOutput"), core)
    assert receipt.status == REJECTED and "binding rejected" in receipt.detail


def test_unbound_draft_is_rejected(core):
    req = _cell_field_request()
    req["handlers"] = {}                           # Cell left with no handler
    receipt = build(req, core)
    assert receipt.status == REJECTED and "no handler" in receipt.detail


# ── elaboration (exercises the C01b reducer) ──────────────────────────────────

def test_elaboration_then_binding_resolves(core):
    # An abstract capability is elaborated into a draft Cell process by a rule, then the
    # draft is bound — the full checked pipeline reduce -> bind -> audit in one build.
    req = {
        "pbml_version": "0.1",
        "model": {"field": {"_type": "float", "_default": 0.0},
                  "cap": {"_type": "cell_cap"}},
        "handlers": {"Cell": {"handler": "CellImpl"}},
        "open": {"outputs": {"field": ["field"]}},
    }
    elaborate = ReactionRule(
        redex={"cap": {"_type": "cell_cap"}, "cell": Absent()},
        reactum={"cell": {"_type": "process", "address": "local:Cell", "config": {},
                          "interval": 1.0, "inputs": {}, "outputs": {"secretion": ["field"]}}},
        label="elaborate-cell")
    receipt = build(req, core, rules=[elaborate])
    assert receipt.status == RESOLVED
    assert receipt.graph["cell"]["address"] == "local:CellImpl"
    assert "cap" not in receipt.graph                 # abstract capability consumed
    assert len(receipt.trace) == 1 and receipt.trace[0]["rule"] == "elaborate-cell"


def test_ambiguous_elaboration_is_blocked(core):
    # Two rules contend at one site: the checked reducer refuses to choose, so the build
    # is BLOCKED (a surfaced incompleteness), not silently resolved one way.
    rebuild = ReactionRule(redex={"_type": "cell", "core": {"_type": "a"}},
                           reactum={"_type": "cell", "core": {"_type": "X"}}, label="rebuild")
    flip = ReactionRule(redex={"_type": "a"}, reactum={"_type": "Y"}, label="flip")
    req = {"pbml_version": "0.1",
           "model": {"cell": {"_type": "cell", "core": {"_type": "a"}}},
           "handlers": {}}
    receipt = build(req, core, rules=[rebuild, flip])
    assert receipt.status == BLOCKED and not receipt.ok
    assert "ambiguity" in receipt.detail
    assert receipt.counterexample is not None          # the rejected-selection witness is kept


def test_elaborated_node_is_marked_as_elaboration_provenance(core):
    # A node a rule mints (not present in the model) is attributed to elaboration, not model.
    req = {"pbml_version": "0.1",
           "model": {"field": {"_type": "float", "_default": 0.0}, "cap": {"_type": "cell_cap"}},
           "handlers": {"Cell": {"handler": "CellImpl"}},
           "open": {"outputs": {"field": ["field"]}}}
    elaborate = ReactionRule(
        redex={"cap": {"_type": "cell_cap"}, "cell": Absent()},
        reactum={"cell": {"_type": "process", "address": "local:Cell", "config": {},
                          "interval": 1.0, "inputs": {}, "outputs": {"secretion": ["field"]}}},
        label="elaborate-cell")
    receipt = build(req, core, rules=[elaborate])
    assert receipt.status == RESOLVED
    assert receipt.source_map["cell"]["source"] == "elaboration"


def test_fresh_link_elaboration_is_deterministic(core):
    # A rule mints an unbound LinkVar edge; its id comes from a PROCESS-GLOBAL counter, so
    # without canonicalization two builds of the same request would differ. build()
    # canonicalizes minted edges, so they are byte-identical.
    req = {"pbml_version": "0.1",
           "model": {"cap": {"_type": "cell_cap"}},
           "handlers": {"Cell": {"handler": "CellImpl"}}}
    elaborate = ReactionRule(
        redex={"cap": {"_type": "cell_cap"}, "cell": Absent()},
        reactum={"cell": {"_type": "process", "address": "local:Cell", "config": {},
                          "interval": 1.0, "inputs": {},
                          "outputs": {"secretion": LinkVar("e")}}},
        label="elaborate-cell")
    first = build(req, core, rules=[elaborate])
    build(req, core, rules=[elaborate])            # advance the global edge counter
    build(req, core, rules=[elaborate])
    second = build(req, core, rules=[elaborate])
    assert first.status == RESOLVED
    assert first.graph == second.graph             # minted edge ids canonicalized
    assert first.graph["cell"]["outputs"]["secretion"] == ["_edges", "~e_0"]


def test_open_path_without_backing_store_is_rejected(core):
    # An open interface that names a store the graph does not contain is rejected — it also
    # closes the error-suppression lever (declaring a phantom open input to mask an unfed one).
    req = _cell_field_request()
    req["open"] = {"outputs": {"ghost": ["nonexistent_store"]}}
    receipt = build(req, core)
    assert receipt.status == REJECTED and "open interface references stores" in receipt.detail


def test_unresolved_address_is_rejected(core):
    # A non-local address the compiler leaves untouched but the static audit cannot resolve.
    req = {"pbml_version": "0.1",
           "model": {"x": {"_type": "process", "address": "remote:NotRegistered", "config": {},
                           "interval": 1.0, "inputs": {}, "outputs": {}}},
           "handlers": {}}
    receipt = build(req, core)
    assert receipt.status == REJECTED and "unresolved addresses" in receipt.detail


def test_unsatisfied_contract_is_blocked(core):
    # A contracted process whose required input has no producer and is not declared open:
    # the static audit flags the unfed obligation, so the build is BLOCKED (not resolved).
    req = {"pbml_version": "0.1",
           "model": {"eater": {"_type": "process", "address": "local:Eater", "config": {},
                               "interval": 1.0, "inputs": {"nutrient": ["nutrient_store"]},
                               "outputs": {}}},
           "handlers": {"Eater": {"handler": "EaterImpl"}}}
    receipt = build(req, core)
    assert receipt.status == BLOCKED and "contract audit unsatisfied" in receipt.detail


# ── the parser directly ───────────────────────────────────────────────────────

def test_parse_build_request_validates():
    req = parse_build_request(_cell_field_request())
    assert isinstance(req, BuildRequest) and req.version == "0.1"
    assert req.open_interface == {"outputs": {"field": ["field"]}}
    with pytest.raises(BuildRequestError, match="pbml_version"):
        parse_build_request({"model": {}})
    with pytest.raises(BuildRequestError, match="mapping"):
        parse_build_request("nope")
