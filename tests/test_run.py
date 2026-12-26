"""The general PBML runner: one method runs any model file; the library manifest
is the trust boundary; the model file never triggers an import."""
import json
from pathlib import Path

import pytest
from process_bigraph import allocate_core

from viva_compiler.run import run_files, run_pbml, register_library, PBMLRunError

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
MODEL = EXAMPLES / "secreting_cell.pbml.json"
LIBRARY = EXAMPLES / "secreting_cell.library.json"


def _core_with_library():
    core = allocate_core()
    register_library(json.loads(LIBRARY.read_text()), core, EXAMPLES)
    return core


def test_runs_the_example_file_no_per_model_python():
    receipt, traj = run_files(MODEL, LIBRARY, steps=5)
    assert receipt.status == "resolved"
    assert [int(v) for v in traj["field"]] == [2, 4, 6, 8, 10]


def test_same_runner_and_library_different_model_data():
    # Change only DATA (default + rate) and reuse the same runner + library:
    # different result, no new code -> the method is general, not per-model.
    model = json.loads(MODEL.read_text())
    model["stores"]["field"]["default"] = 1.0
    model["processes"]["cell"]["config"]["rate"] = 5.0
    receipt, traj = run_pbml(model, _core_with_library(), steps=3)
    assert receipt.status == "resolved"
    assert [int(v) for v in traj["field"]] == [6, 11, 16]


def test_model_naming_an_unprovided_handler_fails_without_importing():
    # The model is DATA: naming a handler the library did not provide must fail
    # at resolution, never by importing something the manifest didn't declare.
    model = json.loads(MODEL.read_text())
    model["processes"]["cell"]["handler"] = "NotInLibrary"
    with pytest.raises(Exception):
        run_pbml(model, _core_with_library(), steps=1)


def test_library_rejects_unknown_version():
    with pytest.raises(PBMLRunError):
        register_library({"pbml_library": "9.9", "components": {}}, allocate_core(), EXAMPLES)


def test_bad_import_spec_is_rejected():
    with pytest.raises(PBMLRunError):
        register_library(
            {"pbml_library": "0.1", "components": {"X": {"import": "no_such_module:Thing"}}},
            allocate_core(), EXAMPLES)
