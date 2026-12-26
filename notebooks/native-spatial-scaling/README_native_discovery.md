# Reusable native Model → Experiment → Evaluate → Synthesize

Follow-on to notebook 07. The new notebook 08 demonstrates two linked scientific
cycles using the actual Discovery Engine hypothesis and model APIs, design-by-invention
scoring, canonical experiment planner/budget allocator, a new native execution
adapter, evaluation and scientific-explanation APIs. A deterministic authored
policy supplies the starting question, candidate models, perturbation domains,
and the conditional next question. It is not an autonomous LLM scientist or
the complete workspace advance_cycle driver.

## Review stack
- Process Bigraph [#313](https://github.com/vivarium-collective/process-bigraph/pull/313):
  binary generation-zero assets and conservative borrowed-buffer optimization.
- Viva Compiler [#7](https://github.com/vivarium-collective/viva-compiler/pull/7):
  reusable checked native templates with exact typed data slots.
- Discovery Engine [#371](https://github.com/vivarium-collective/discovery-engine/pull/371):
  canonical budgeted runs -> real native execution with provenance and resume.
- Existing native providers [viva-lammps #16](https://github.com/vivarium-collective/viva-lammps/pull/16)
  and [Spatio-Flux #98](https://github.com/vivarium-collective/spatio-flux/pull/98).

## Run
Linux, C++17 and LAMMPS SDK/headers and shared library discoverable at runtime.
The same environment / single-thread flags as notebook 07 apply. Install the
pinned sources in requirements-native-discovery.txt; run:
```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 UCX_TLS=self
python -c 'from scale_model import compile_libraries; compile_libraries()'
python benchmark_optimized.py
python investigation.py
python render_videos.py
jupyter notebook 08_Native_Closed_Discovery.ipynb
```
FFmpeg with libx264 is needed for MP4 export. Full simulation artifacts, native plans,
binary initial/final snapshots, and individual signed-by-content execution receipts
are generated locally. Published evidence contains actual run records and compact
receipts and visualizations, not all multi-megabyte raw arrays. Each video is
generation-zero and actual native barrier-state replay, validated against the
original final full arrays. Largest-domain transfer is at fixed density, not
a grid refinement study.

## Exact execution environment and scope
The local test used the installed viva-discovery-engine 0.9.10 phase APIs plus
the main-branch experiment_plan.py, experiment_budget.py and experiment_utility.py
from commit 68ae227f0042f755dd851048321e70bca09b47b0 and the new native adapter.
The pinned source checkout is the intended review environment; installing and
testing its entire current main dependency stack in a fresh CI environment is
outstanding. The core and provider source overlays match the PR changes; native
library and host hashes are recorded in receipts. The library's fixed-size
common-clock host, LAMMPS C API, native explicit (not implicit FiPy) transport,
and exact cascade are inherited from the previous demo. No MPI/GPU, general
SBML or topology-changing execution is claimed.

The synthetic reference is a known dual-guidance experiment at independent
seeds, not biomedical ground truth. Held-out prediction bands are heuristic
±2 sample SD with minimum widths, not confidence intervals. Effects are
descriptive paired-seed simulation interventions. Data movement counters are
host-level buffer traffic, not a claim of end-to-end zero copy. The new
template eliminates repeated structural compilation, not provider asset parsing,
solver work, or all run setup. Single matched performance runs per scale are
indicative, not a statistically rigorous speed guarantee.
