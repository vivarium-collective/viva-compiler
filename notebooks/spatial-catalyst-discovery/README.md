# Spatial reactive catalysts -- two discovery cycles

[Open the executed notebook](06_Spatial_Reactive_Catalyst_Discovery.ipynb).

This is an executed **synthetic** multiscale integration benchmark, not a validated biological model. It couples 64 coarse-grained mobile catalyst particles in a periodic two-dimensional LAMMPS box to a 6×6 equal-volume reaction–diffusion grid. Two hypotheses differ only in whether substrate steers the catalysts. The Discovery Engine makes a prospective simulation-driven experiment choice and then repeats the cycle on a follow-up about diffusion.

## Model and synchronization

- Catalyst positions deposit a conserved nearest-cell occupancy count (n_{ij}); local reaction coefficient (k_{ij}=k_0 n_{ij}/(64/36)). Tellurium's existing time-driven Process integrates all 72 species in one SBML/Antimony model (native RoadRunner/CVODE).
- Spatio-Flux's existing DiffusionAdvection leaf transports A and B with periodic boundary conditions, no clipping. Its delta is added to the reacted state; this is a first-order reaction-then-diffusion split.
- The first Fourier harmonic of substrate produces a periodic attractive force in the LAMMPS plugin, not an exact local chemotaxis law. Force coefficients are updated every macro interval. The MD engine and field engine consume the previously committed snapshot (Jacobi exchange), and both advance to the same barrier. Every run checks time equality, previous-snapshot occupancy, nonnegativity, particle count, and conservation of total A+B.
- `CompositeSpec` and checked tensor/fill compose two abstract regions. Explicit bigraph rewrites elaborate them to contract-sorted Process sites. The compiler binds a native-ABI or released-package MD provider and the field adapter, audits, produces a content-addressed realization, and materializes a real Process Bigraph Composite. The two field operators are currently inside one time-driven adapter to make the splitting order explicit; they are not yet independently scheduled graph nodes.
- `CatalystPlugin` is the existing `viva-lammps` LammpsModel seam. `NativeCatalystMD` is a second provider of precisely the same face: it consumes the same generated script through the existing v1 C ABI, including explicit force binding, borrowed-buffer validation, and resident LAMMPS state. Python still drives the macro scheduler and per-grid coupling; the previous fully native host does not support this bidirectional graph. This is not a claim of all-native runtime.

## Reproduce (Linux, Python 3.12, g++, MPICH)

Use a fresh virtual environment. Install tested core pilot pins and solver wheels; optional Workbench/dashboard extras are deliberately excluded from the two provider installs.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps 'viva-lammps @ git+https://github.com/vivarium-collective/viva-lammps.git@b7011d0419949f8499ed449ef776ef5c188b67d2' spatio-flux==1.5.5
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:${LD_LIBRARY_PATH:-}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# Single-rank sandbox only, not a general MPI configuration:
export UCX_TLS=self
bash native/build.sh
SPATIAL_EVIDENCE=evidence/replay python investigate.py
python benchmark.py
jupyter notebook 06_Spatial_Reactive_Catalyst_Discovery.ipynb
```

The pinned core includes the overwrite-array audit fix on the process-bigraph experimental branch, **not main**. Direct pins are not a full transitive lock; install steps have not been tested on another machine. The transport adapter imports the exact installed Spatio-Flux numerical leaf without initializing optional dashboard registries (the installed pbg-superpowers compatibility shim did not provide its legacy import).

## Evidence and discovery closure

- `evidence/summary.json.gz`: both cycles, all run summaries, complete spatial traces for selected held-out arms. 52 compiled simulator runs (4 verification, 30 predictions, 18 held-out).
- `evidence/build-receipts.json.gz` and `evidence/realizations.json.gz`: complete provenance for the 52 runs.
- `evidence/cycle-{1,2}/`: question, hypotheses, model requests/routes, search, committed experiment, evaluation and evidence-fingerprinted synthesis. All experiment designs were committed before held-out execution. The predictor callback compiles and runs on demand, rather than reading a table of precomputed responses.
- `evidence/benchmark.json`: warm, alternating-order, equal-readout comparison of the two MD integration paths. Six extra paired executions plus one warm-up; not included in the 52. First-call/JIT timing is not a valid performance comparison.
- Actual viva-emitters ParquetEmitter and RunReader round-trip one selected trace per cycle. Prediction bands are heuristic (three samples, not confidence intervals); synthetic observations are generated from an independent seed set and the released LAMMPS provider, not an independent physical model or wet-lab data. No biological discovery is claimed.
- Question/hypotheses and the feedback policy are authored; existing Discovery Engine functions validate proposals, route acquisition, choose perturbations, register predictions, evaluate support and validate/fingerprint explanations. The local controller actually invokes the compiler and execution through these operations. It is not yet an integrated engine CLI/agent release.
- The second question is generated by an explicit conditional policy from a fingerprinted first-cycle outcome, and the next study uses parent-linked model versions; if the first result does not distinguish alternatives, it abstains from that follow-up. This is a concrete computational closure witness, not unbounded autonomous research.

## Next engineering targets

Generalize ABI bindings and the native host's explicit snapshot semantics; move the adapter/contract to the existing provider packages rather than maintaining overlapping wrappers; split chemistry and transport into first-class scheduled processes with versioned operator-splitting/reducer policies; verified SDK integrations for RoadRunner and COPASI; dependency lock + multi-platform CI; spatial refinement and real observed trajectories, including alternate force laws and independent physical validation.
