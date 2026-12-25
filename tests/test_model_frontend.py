"""C04: the PBML load_model front end — a domain source language that lowers to the one
native graph with an inspectable derivation, rejecting what cannot lower (ADR-PBML-A1/A3).

Proves: a PBML document lowers to a BuildRequest that builds to the SAME open native graph
as the hand-written native request (one source of truth, no second graph); the derivation
maps every source element to its native path; lowering is deterministic (same document →
same request → same content-addressed pin); and a malformed / unknown / un-lowerable
construct is rejected, not silently reinterpreted.
"""
from __future__ import annotations

import warnings

import pytest
from process_bigraph import DraftProcess, Process, allocate_core, draft_process

from viva_compiler import (
    RESOLVED, LoadedModel, PBMLModelError, build, build_model, load_model,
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


class NoOutput(Process):
    def inputs(self):  return {}
    def outputs(self): return {}
    def update(self, state, interval): return {}


class Sensor(Process):                      # a directly-addressed executable (no draft)
    def inputs(self):  return {"level": "float"}
    def outputs(self): return {"reading": "float"}
    def update(self, state, interval): return {"reading": state["level"]}


@pytest.fixture
def core():
    c = allocate_core()
    c.register_link("Cell", Cell)
    c.register_link("CellImpl", CellImpl)
    c.register_link("NoOutput", NoOutput)
    c.register_link("Sensor", Sensor)
    return c


def _pbml_cell_field():
    return {
        "pbml_model": "0.1",
        "name": "open-cell-field",
        "stores": {"field": {"type": "float", "default": 0.0}},
        "processes": {"cell": {"kind": "Cell", "handler": "CellImpl", "interval": 1.0,
                               "inputs": {}, "outputs": {"secretion": "field"}}},
        "expose": {"outputs": {"field": "field"}},
    }


def _native_cell_field():
    # the hand-written native BuildRequest the PBML document should lower to.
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


# ── lowers to the one native graph ─────────────────────────────────────────────

def test_pbml_lowers_to_the_same_native_request():
    loaded = load_model(_pbml_cell_field())
    assert isinstance(loaded, LoadedModel) and loaded.version == "0.1"
    assert loaded.request == _native_cell_field()          # bare name -> path, sections -> flat


def test_front_end_builds_the_same_open_native_graph(core):
    via_pbml = build(load_model(_pbml_cell_field()).request, core)
    via_native = build(_native_cell_field(), core)
    assert via_pbml.status == RESOLVED
    assert via_pbml.graph == via_native.graph              # one semantic source graph
    assert via_pbml.pin.graph_digest == via_native.pin.graph_digest   # content-addressed


def test_build_model_convenience_returns_derivation_and_receipt(core):
    loaded, receipt = build_model(_pbml_cell_field(), core)
    assert receipt.status == RESOLVED and receipt.graph["cell"]["address"] == "local:CellImpl"
    assert loaded.name == "open-cell-field"


# ── inspectable derivation (the reference-path mapping) ────────────────────────

def test_derivation_maps_every_source_to_its_native_path():
    deriv = {d["source"]: d for d in load_model(_pbml_cell_field()).derivation}
    assert deriv["stores.field"]["native_path"] == "field"
    assert deriv["stores.field"]["kind"] == "store"
    assert deriv["processes.cell"]["native_path"] == "cell"
    assert deriv["processes.cell"]["address"] == "local:Cell"
    assert deriv["processes.cell"]["handler"] == "CellImpl"
    assert deriv["processes.cell.outputs.secretion"]["wire"] == ["field"]
    assert deriv["expose.outputs.field"]["wire"] == ["field"]


def test_lowering_is_deterministic(core):
    doc = _pbml_cell_field()
    assert load_model(doc).request == load_model(doc).request
    assert build(load_model(doc).request, core).pin == build(load_model(doc).request, core).pin


def test_explicit_path_wire_is_preserved():
    doc = _pbml_cell_field()
    doc["processes"]["cell"]["outputs"]["secretion"] = ["field"]   # explicit path, not a name
    assert load_model(doc).request["model"]["cell"]["outputs"]["secretion"] == ["field"]


def test_derivation_records_store_default_and_handler_binding():
    deriv = {(d["source"], d["kind"]): d for d in load_model(_pbml_cell_field()).derivation}
    assert deriv[("stores.field", "store")]["default"] == 0.0
    assert deriv[("processes.cell.handler", "handler")]["binds_kind"] == "Cell"
    assert deriv[("processes.cell.handler", "handler")]["handler"] == "CellImpl"


def test_loaded_request_does_not_alias_the_input_document():
    doc = _pbml_cell_field()
    loaded = load_model(doc)
    # mutating the lowered request must not reach back into the source document.
    loaded.request["model"]["cell"]["config"]["injected"] = True
    loaded.request["model"]["field"]["_default"] = 99.0
    assert "injected" not in doc["processes"]["cell"].get("config", {})
    assert doc["stores"]["field"]["default"] == 0.0


def test_multi_store_multi_process_with_inputs_wiring_builds(core):
    # two stores, two processes, a process whose INPUT reads a store another writes.
    doc = {
        "pbml_model": "0.1",
        "stores": {"field": {"type": "float", "default": 0.0},
                   "reading": {"type": "float", "default": 0.0}},
        "processes": {
            "cell": {"kind": "Cell", "handler": "CellImpl",
                     "outputs": {"secretion": "field"}},
            "sensor": {"kind": "Sensor",                       # direct-address, no handler
                       "inputs": {"level": "field"}, "outputs": {"reading": "reading"}},
        },
        "expose": {"outputs": {"reading": "reading"}},
    }
    loaded, receipt = build_model(doc, core)
    assert receipt.status == RESOLVED
    assert receipt.graph["cell"]["address"] == "local:CellImpl"   # draft bound
    assert receipt.graph["sensor"]["address"] == "local:Sensor"   # direct, left as-is
    assert receipt.graph["sensor"]["inputs"]["level"] == ["field"]
    # the direct-address process is pinned as a dependency (no handler entry needed).
    assert any("Sensor" in v for v in receipt.pin.dependency_identities.values())


# ── fails closed: an AST that cannot lower is rejected, not reinterpreted ──────

def test_unsupported_version_rejected():
    with pytest.raises(PBMLModelError, match="pbml_model"):
        load_model(dict(_pbml_cell_field(), pbml_model="9.9"))


def test_unknown_section_rejected():
    with pytest.raises(PBMLModelError, match="unknown PBML section"):
        load_model(dict(_pbml_cell_field(), reactions={}))


def test_process_without_kind_rejected():
    doc = _pbml_cell_field()
    del doc["processes"]["cell"]["kind"]
    with pytest.raises(PBMLModelError, match="must declare a string 'kind'"):
        load_model(doc)


def test_store_without_type_rejected():
    doc = _pbml_cell_field()
    doc["stores"]["field"] = {"default": 0.0}
    with pytest.raises(PBMLModelError, match="must declare a string 'type'"):
        load_model(doc)


def test_bad_wire_type_rejected():
    doc = _pbml_cell_field()
    doc["processes"]["cell"]["outputs"]["secretion"] = 42
    with pytest.raises(PBMLModelError, match="wire must be"):
        load_model(doc)


def test_store_process_name_collision_rejected():
    doc = _pbml_cell_field()
    doc["stores"]["cell"] = {"type": "float"}            # 'cell' is also a process
    with pytest.raises(PBMLModelError, match="both a store and a process"):
        load_model(doc)


def test_conflicting_handler_for_same_kind_rejected():
    doc = _pbml_cell_field()
    doc["processes"]["cell2"] = {"kind": "Cell", "handler": "NoOutput",   # same kind, other handler
                                 "outputs": {"secretion": "field"}}
    with pytest.raises(PBMLModelError, match="different handlers"):
        load_model(doc)


def test_unknown_process_key_rejected():
    doc = _pbml_cell_field()
    doc["processes"]["cell"]["speed"] = 3
    with pytest.raises(PBMLModelError, match="unknown key"):
        load_model(doc)


def test_wire_to_undeclared_store_rejected():
    # a typo'd store name must be rejected at lowering, not silently wired to a phantom store.
    doc = _pbml_cell_field()
    doc["processes"]["cell"]["outputs"]["secretion"] = "feild"   # typo
    with pytest.raises(PBMLModelError, match="not a declared store"):
        load_model(doc)


def test_expose_to_undeclared_store_rejected():
    doc = _pbml_cell_field()
    doc["expose"]["outputs"]["field"] = "ghost"
    with pytest.raises(PBMLModelError, match="not a declared store"):
        load_model(doc)


def test_non_mapping_inputs_rejected():
    doc = _pbml_cell_field()
    doc["processes"]["cell"]["inputs"] = "not-a-map"
    with pytest.raises(PBMLModelError, match="must be a mapping"):
        load_model(doc)


def test_init_refine_not_expressible_in_v01():
    # per-process store overrides are a native per-kind concept; reject, don't mis-lower.
    doc = _pbml_cell_field()
    doc["processes"]["cell"]["init"] = {"field": {"_default": 3.0}}
    with pytest.raises(PBMLModelError, match="unknown key"):
        load_model(doc)


def test_lowered_but_nonconforming_handler_is_a_build_rejection_not_a_lower_error(core):
    # The front end lowers fine; the NATIVE pipeline (not the loader) rejects the bad bind.
    doc = _pbml_cell_field()
    doc["processes"]["cell"]["handler"] = "NoOutput"      # does not supply 'secretion'
    loaded, receipt = build_model(doc, core)
    assert isinstance(loaded, LoadedModel)
    assert receipt.status != RESOLVED and "binding rejected" in receipt.detail
