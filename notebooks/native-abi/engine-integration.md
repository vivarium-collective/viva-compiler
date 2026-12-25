# Native simulator provider architecture -- ecosystem migration

## One contract, multiple executable realizations

Use the audited process-bigraph as the semantic model; a simulator provider is
an implementation of a declared face, not an alternative model format.
A compiler selects a provider by compatible capability, exact face, update
algebra, time semantics, dependency versions and platform. It must reject an
unsupported realization rather than silently translating overwrite into delta
or changing integration semantics. The process-bigraph native module ABI is
the shared binary boundary. Engine-core can offer provider manifest helpers,
shared semantic contracts, SBML ID mapping and testing fixtures, but should
not implement another scheduler. Python remains a construction, analysis and
fallback target. Execute compiled native modules in a native host.

The pilot implements a statically wired common-barrier schedule with Process
modules followed by acyclic Steps, and scalar/array absolute stores. It does
not yet implement coupled process inputs, additive reductions or multi-rate
scheduling. These are requirements for production use; this document proposes
the next contract, not capabilities already present in the pilot.

## Repository seams

| Repository | Existing useful boundary | Native-provider extension |
|---|---|---|
| process-bigraph | Process/Step, engine, typed wires | versioned C ABI header; native schedule, validated store operations, borrowed buffers, errors; keep reference Python engine |
| bigraph-schema | schema, apply/reconcile | canonical face IDs with shape, units, quantity, clock and update semantics; lower safe subset into storage layout |
| viva-compiler | checked realization | provider resolver and native lowering; execution receipts with concrete build and asset hashes |
| engine-core (package viva-engine-core) | EngineProcess, UniformTimeCourseStep, provenance | shared protocol metadata, manifests, compliance fixtures for simulation/UTC/steady state; no simulator-specific runtime |
| viva-lammps | LammpsModel, LammpsModelProcess | resident LAMMPS adapter consuming data/script and observation descriptors from the existing plugin seam; no one adapter per model |
| viva-tellurium | TelluriumProcess, BaseTelluriumStep, TelluriumFullReportUTCStep | native RoadRunner C API adapter; use Tellurium/Antimony for construction/preprocessing; preserve existing Python provider |
| viva-copasi | BaseCopasi, CopasiUTCProcess, CopasiFullReportUTCStep, ParameterEstimationStep | native COPASI C++ task adapter behind the same external C ABI; isolate instances/global library resources; retain basico/SWIG path |
| viva-cobra | COBRApy solver wrapper | optional resident native LP backend; do not assume COBRApy objects are a C ABI |
| viva-emitters | emitter protocols | native bulk observations with explicit emission policy and Parquet/Arrow writer |
| viva-discovery-engine | model and experiment operations | select provider realization, bind experiment design, run batches, compare results/provenance; treat failures as evidence, not success |

Source references:
- RoadRunner C API (floating species IDs, concentrations, bulk set):
  https://sys-bio.github.io/roadrunner/OriginalDoxygenStyleDocs/html/group__floating.html
- COPASI C++ API: https://copasi.org/static/API_Documentation/
- FMI 3 co-simulation: https://fmi-standard.org/docs/3.0/

## Production provider declaration (proposed)

A package declares one or more capabilities and alternative implementation
variants; a per-model materialization generates the exact typed face and
engine configuration. Registry discovery should not execute arbitrary provider
code on behalf of a model: resolve a trusted installed package and validate
the ABI, build ID, platform, native library and assets. Explicit backend
requests fail closed, and automatic fallback records the reason in the receipt.

    capability: sbml.time_evolution
    provider: viva-tellurium
    backend: native
    abi: viva.simulator/1
    implementation: roadrunner
    library: libviva_roadrunner.so
    state:
      species: {dtype: f64, shape: [N], ids: sbml-floating-species}
      quantity: concentration
      units: model-defined-and-validated
    time: {kind: continuous, advance: communication_interval}
    update: absolute
    capabilities: [resident_state, deterministic_ode]
    unsupported: [dynamic_model_replacement, stochastic, checkpoint]

This is a template, not an installed provider: N, species IDs, exact units,
clock, solver settings, asset hashes and library paths are resolved at compile
time. A raw vector face alone does not establish scientific substitutability.
Task providers (UTC trajectory, parameter estimation, FBA, steady state)
need their own invocation/result semantics; do not impersonate time-driven
Processes. FMI importer adapter may be a later general bridge to other tools.

## RoadRunner first

Keep SBML source and settings as immutable config assets; compile Antimony
once before launching. Create one RoadRunner handle per process instance in
the native module. Pin version and tested C SDK. Load source, configure
solver/tolerances, establish exact requested ID order and quantity. Advance
to communication time with continuous solver state, read the selected
concentrations/rates into module-owned arrays, return borrowed views. On
failure record engine error and actual time reached. Do not call Python in
the integration loop. Batch trajectories use a task capability. Avoid model
load/reset and pandas/dictionary materialization per tick.

SDK note: the tested Python libroadrunner 2.12.0 wheel exposes a SWIG
extension and no standalone exported C API symbols in that extension. Do not
link private C++ symbols or use embedded Python and label it native. Bundle
or link a pinned supported C API SDK and test loader compatibility in CI.
Native provider integration has not yet been tested against this SDK.

For interchangeability with the present TelluriumProcess, document that
coupled_species emits deltas while standalone output is overwrite; the
existing optional model_in port allows model reload. V1 pilot cannot support
these features, so use a separate restricted exact-face native descriptor or
keep Python until native snapshot/reducer/reload support is implemented.

## COPASI second

Use the supported compiled C++ library; keep C++ object ownership entirely
inside the module and expose only the common C ABI. Handle root-container
lifecycle, datamodel ownership, trajectory task initialization and state
continuity explicitly. Avoid reimport or basico high-level species
manipulation each barrier. Map SBML IDs and quantities to the COPASI model
on create, then use indexed bulk transfers. Start with deterministic UTC
evolution, separately add stochastic and steady-state capability descriptors
and parameter estimation task support. Compare task configurations and
behavior; do not assume every SBML feature has equivalent support.

## Performance and correctness acceptance

1. Build/install the native SDK and adapter from a clean CI environment.
   Validate exported symbol, ABI version/size, dependencies, errors and
   create/advance/read/close cycles, memory lifetime and multiple instances.
2. Test SBML analytic decay, reversible reactions, boundary species,
   differing compartments, amounts vs concentrations, event timing,
   nonnegative invariants, parameter changes, and species/reaction ordering.
   Reject unsupported features, especially stochastic settings without
   reproducible seed semantics.
3. Compare Python and native variants with the same solver version, model,
   algorithm, tolerance, initial condition, interventions and output payload.
   Compare against analytic or independently validated reference values,
   not just against each other. Specify tolerances per observable.
4. Extend native lowering to initial snapshots, Previous/Current wire epochs,
   transactional updates, additive reducers, solver clock negotiation and
   event/rollback semantics. Test two interacting simulator modules and
   conservation across their shared stores.
5. Benchmark warm and cold, 100–10000 exchange barriers, many independent
   models, few/large arrays, mixed engines and realistic workloads. Report
   setup, kernel, synchronization, copies, emission, memory, and total time.
   Use at least 10 repetitions, identical payloads and threads, report median
   and spread. Compare direct solver, Python Composite and native Composite.
6. Discovery: build one model with two provider realizations; execute an
   identical experiment across both; persist actual asset/binary/solver
   versions, output checks, failure reasons, timing and backend identity.
   Only use the faster provider for a capability after validation.

Neither Tellurium nor COPASI native adapter is released or benchmarked here.
The demonstrated native host currently loads independent LAMMPS and ledger
modules. Existing wrappers remain usable and unchanged until the matching
native semantics pass these tests.
