# Process-bigraph model language -- core migration pilot

These three executed notebooks demonstrate a native model-building algebra, checked compilation, and execution through the existing process-bigraph `Composite`. They are a coherent pilot across three companion feature branches, not a release or replacement of the existing ecosystem.

## Notebooks (open in GitHub)

| Notebook | What it demonstrates |
|---|---|
| [01 -- Native model-building algebra](01_Native_Model_Building_Algebra.ipynb) | Typed tensor and site substitution, place/link composition, contextual rewrite, normal forms and trace. |
| [02 -- Contracts, binding and execution](02_Contracts_Binding_and_Execution.ipynb) | Compile without instantiation, reject invalid bindings before runtime, and compare native realizations with different mechanisms. |
| [03 -- Spatial tissue: full pipeline](03_Spatial_Tissue_Full_Pipeline.ipynb) | Open spatial model, construction, elaboration, handler binding, audit, execution, comparison and model revision. |

Results are embedded in the notebooks. The final notebook runs a synthetic 16 x 16 periodic tissue with epithelial and immune biomass, nutrient and signaling fields, and six native edges. It checks 150 runtime predicates (none skipped or violated), preserves a mass ledger within floating-point tolerance, and compares scan and heap schedules. This is a numerical and architectural demonstration, not a calibrated biological model.

![Spatial simulation](evidence/Spatial_Core_Simulation.png)

## Companion branches and reproducible execution

- [bigraph-schema -- checked construction](https://github.com/vivarium-collective/bigraph-schema/tree/pbml/core-pilot)
- [process-bigraph -- audit and runtime contracts](https://github.com/vivarium-collective/process-bigraph/tree/pbml/core-pilot)
- [viva-compiler -- build, plan, materialize, and notebooks](https://github.com/vivarium-collective/viva-compiler/tree/pbml/core-pilot)

The pilot was tested on Python 3.12. From a fresh virtual environment:

```bash
git clone --branch pbml/core-pilot https://github.com/vivarium-collective/viva-compiler.git
cd viva-compiler
python -m venv .venv
source .venv/bin/activate
python -m pip install -r notebooks/core-migration/requirements.txt
python -m pip install "bigraph-schema @ git+https://github.com/vivarium-collective/bigraph-schema.git@175dda94e5e40704c2b24f640d94a3dfb9ff399a" "process-bigraph @ git+https://github.com/vivarium-collective/process-bigraph.git@2fbebf2106aa5bdf5a8960dd82e20b8b5e43b106"
python -m pip install -e . --no-deps
python -m pip install jupyterlab
jupyter lab notebooks/core-migration
```

Alternatively, execute the notebook code cells and capture their outputs directly with:

```bash
python notebooks/core-migration/execute_notebooks.py
cd notebooks/core-migration
python -m pytest -q integration
```

## Evidence and limitations

- [Test summary](evidence/test_summary.json) -- process-bigraph: 77 passed; viva-compiler: 22 passed; focused: 53 passed. The schema suite improved from 1,372 to 1,383 passes, retaining the same six fast-dispatch baseline failures in the test environment. These are overlapping test scopes, not additive totals.
- [Spatial metrics](evidence/spatial_metrics.json), [trajectories](evidence/spatial_trajectories.csv), [build receipt](evidence/spatial_build_receipt.json), and [realization](evidence/spatial_realization.json).
- [Declarative model](demo/tissue.model.yaml), [build request](demo/tissue.build.yaml), and [native process definitions](demo/spatial_model.py).
- The saved outputs were captured in fresh IPython processes in the local pilot before publication, with the same patched files. The source pins recorded by the build request describe the upstream bases plus the local pilot overlay. GitHub Actions and clean external installation are not yet verified. The notebooks are deliberately small and do not establish general simulation scalability or biological validity.
