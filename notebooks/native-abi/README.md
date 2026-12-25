# Native process-bigraph ABI pilot -- reactive molecular dynamics

An opt-in C ABI target for process-bigraph, checked native lowering in viva-compiler,
and a production LAMMPS reactive molecular model. This is a common-barrier
subset, not a finalized general ABI.

## Start here

- [Executed notebook](04_Reactive_MD_Native_ABI.ipynb) -- model algebra, native
  graph, real simulation, measured performance, Discovery Engine experiment.
- [Composite specification](reactive_md/reactive_molecules.composite.yaml):
  existing CompositeSpec generator vocabulary, with explicit parameters.
- [Model](reactive_md/model.py): checked tensor/site fill, contextual fusion rewrite,
  typed handler binding, LAMMPS inputs and forward/reverse topology templates.
- [Native lowering](reactive_md/native_execution.py): derives links from the audited
  realization; two independent C++ libraries implement the same C ABI.
- [Discovery experiment](reactive_md/investigation.py): real ModelBuildRequest,
  ModelVersion and ExperimentSearchSpace / design_by_invention APIs. Forward
  simulations select an intervention, held-out seeds exercise a committed rule.
- [Native core](https://github.com/vivarium-collective/process-bigraph/tree/pbml/native-abi-pilot/process_bigraph/native)
  and [compiler native target](https://github.com/vivarium-collective/viva-compiler/blob/pbml/native-abi-pilot/viva_compiler/native.py).

## Reproduce (Linux x86-64, Python 3.12, g++ / gcc)

From the compiler repository root on the pbml/native-abi-pilot branch:

    python -m venv .venv
    source .venv/bin/activate
    python -m pip install -r notebooks/native-abi/requirements.txt
    python -m pip install "bigraph-schema @ git+https://github.com/vivarium-collective/bigraph-schema.git@175dda94e5e40704c2b24f640d94a3dfb9ff399a" "process-bigraph @ git+https://github.com/vivarium-collective/process-bigraph.git@pbml/native-abi-pilot"
    python -m pip install -e . --no-deps
    export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib:${LD_LIBRARY_PATH:-}"
    export OMP_NUM_THREADS=1
    cd notebooks/native-abi
    bash native/build.sh
    python -m pip install jupyterlab
    jupyter lab 04_Reactive_MD_Native_ABI.ipynb

The Linux LAMMPS wheel needs MPICH. For a user install, point LD_LIBRARY_PATH
at the lib directory containing libmpi.so.12. In our restricted single-rank
environment we also used UCX_TLS=self to avoid unavailable MPI socket/shared
memory transports. This is not a general MPI deployment setting.

## Scope and conclusions

- Real LAMMPS integration and bond/react topology reactions, same initialized
  state/script for both Python and native targets. No numerical solver or
  reaction sampler reimplemented. Atom count, bond capacity and event ledger
  audited at observation barriers.
- The direct Python LAMMPS baseline already batches native solver calls.
  Native orchestration avoids Python graph and array-state management; the
  Python path publishes full positions at each barrier while the scalar-only
  native path does not. This is not an equal-array-readout benchmark or
  production performance claim.
- Discovery Engine searched temperature 0.4, 0.8, 1.4 using 18 training runs
  then ran nine held-out runs (three per mechanism including the disabled
  control). Actual viva-emitters ParquetEmitter and RunReader were exercised.
  This is a synthetic software-validation experiment, not experimental
  evidence about real chemistry.
- Existing viva-lammps has a LammpsModel plugin seam: build_data, build_script,
  ports, read_observables and on_step. We inspected that source, but the package
  is not available in the test package index; this pilot does not change the
  repository. Next: move the generic ABI provider into viva-lammps and retain
  LammpsModelProcess as an alternate backend, not one Process per model.
- Coarse-grained reduced units; stochastic topology changes do not enforce
  detailed balance. The thermostat and reactions exchange energy. The
  initial bond/create + bond/break approach was retired after identifying a
  documented coupling issue; bond/react uses two explicit templates instead.
- ABI preview: common tick grid, overwrite stores, one writer, static DAG
  steps, contiguous CPU i64/f64. General multi-rate DEVS scheduling, dynamic
  rewrites, reducers, GPU buffers, native checkpoint/restart, cancellation and
  cross-language/platform compatibility CI remain to be implemented. Do not
  merge until review and clean installation/CI verification.
