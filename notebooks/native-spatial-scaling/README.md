# Native spatial scaling -- orchestration beyond Python

This is the follow-on to the [flagship discovery notebook](https://github.com/vivarium-collective/viva-compiler/tree/pbml/spatial-catalyst-discovery). It is an engineering investigation of the Model and Experiment operations, not a fresh full autonomous Discovery Engine investigation. It uses a synthetic periodic catalyst cascade, rather than a fitted biological system.

## Review stack
- process-bigraph [#312](https://github.com/vivarium-collective/process-bigraph/pull/312): C++ host, frozen previous-generation buffers, clocked current Step DAG, typed initial/final states.
- viva-compiler [#5](https://github.com/vivarium-collective/viva-compiler/pull/5): checked graph lowering to ABI plan.
- viva-lammps [#16](https://github.com/vivarium-collective/viva-lammps/pull/16): optional resident C API provider.
- spatio-flux [#98](https://github.com/vivarium-collective/spatio-flux/pull/98): optional native exact cascade / explicit periodic diffusion / sensing. Not the implicit FiPy solver.
All are draft PRs against existing projects; not production merges. Core dependencies must land first.

## Reproduce (Linux, C++17 compiler, LAMMPS SDK with headers and shared library, MPI runtime)
Create an isolated Python environment and install requirements.txt. The LAMMPS library must be discoverable at run time; consult provider README for build and dynamic linker configuration. Use single-threaded settings for timing comparisons. Exact source trees used in the run were local overlays of the pinned predecessors; the same changes are now committed in the PRs.
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UCX_TLS=self
python -c 'from scale_model import compile_libraries; compile_libraries()'
python scale_model.py 8
python benchmark.py 16 32 64 128
python high_exchange.py
jupyter notebook 07_Native_Spatial_Scaling.ipynb
```
The notebook includes captured results and a small executable replay. The full benchmark generates binary snapshots, checked realization, asset hashes and provenance receipts on disk per run. Published visualization is a downsampled derivative, not the complete array. The original independent validation used released Spatio-Flux 1.5.5 explicit diffusion separately from current source. Installation of all pins in a clean GitHub CI environment has not yet been verified. No GPU/MPI distributed simulation or general native SBML runtime was tested.

Timing: paired runs use identical compiled provider libraries in both paths. Native loop timing includes the run loop and scalar output; Python loop uses actual Composite, ABI bridge and corresponding scalar output, plus final snapshot writes. Total times include startup/materialization; compilation is separately measured. Small samples and shared CPU environment limit generalization. Finer communication and coarse coupling schedules represent distinct numerical approximations, so compare within each paired trial, not final chemical values between schedules.
