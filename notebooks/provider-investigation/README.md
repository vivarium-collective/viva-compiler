# Checked provider substitution in a mechanistic investigation

One Process Bigraph model interface, two existing Viva providers, two competing reaction mechanisms and a Discovery Engine experiment-design/evaluation cycle.

**Read the executed notebook first:** [05_Existing_Viva_Provider_Investigation.ipynb](05_Existing_Viva_Provider_Investigation.ipynb).

This is a synthetic verification study, not a biological discovery or an empirical fit. It tests exact checked source-to-execution and integration with released packages. The original Python UTC Steps invoke the existing RoadRunner and COPASI solvers, through small port/shape-normalizing adapters. No native ABI or co-simulation speedup is asserted. Provider processes are isolated because of native SBML-library collision risk. The compiler checks wiring, ports and declared semantics, not a proof of dynamics; analytic and conservation checks run explicitly. The hypothesis proposal and question are authored; experiment selection, prediction registration and claim support use existing Discovery Engine functions. Synthesis is an authored bounded conclusion and follow-up, not an autonomous end-to-end agent run.

## Reproduce

Install requirements in an isolated Python environment with compatible native solver wheels. Pins are the actual tested pilot commits and direct package versions, not a transitive lockfile. The two providers must run in separate processes.

```sh
python -m pip install -r requirements.txt
python checked_sbml.py batch tellurium replay/tellurium
python checked_sbml.py batch copasi replay/copasi
PROVIDER_EVIDENCE_DIR=replay python investigation.py
jupyter notebook 05_Existing_Viva_Provider_Investigation.ipynb
```

Use a new replay directory per run to avoid reusing Parquet run IDs. The executed notebook reads the original committed evidence and performs an independent provider replay in a temporary directory.

## Evidence

- `evidence/summary.json`: numerical verification, decision, predictions, observations, verdict, emission readback, and all trajectories.
- `evidence/model-operation.json` and `evidence/experiment-operation.json`: real Discovery Engine API results, model versions and per-run realization IDs.
- `evidence/{tellurium,copasi}/batch.json`: raw trajectories and checks.
- `evidence/build-receipts.json` and `evidence/realizations.json`: complete compiler artifacts for all 12 runs, keyed by backend/mechanism/duration.

## Integration boundaries

- The same source model is elaborated by contextual rewrite to a contract-sorted UTC Step; provider binding, realization and planning precede actual `Composite` execution. The trajectory ledger is a connected Step.
- The scenario uses zero-time orchestration of time-course tasks, not independently advancing coupled simulation processes.
- Adapters belong in provider packages once the normalized trajectory contract is agreed; avoid new parallel wrapper frameworks.
- Preserve hypotheses/models separately from execution realization IDs; separate observations from predictions.
- Next: negative contract tests across actual provider adapters, stochastic/multirate coupled benchmark, reproducible dependency lock, real data, native provider ABI performance measurement.
