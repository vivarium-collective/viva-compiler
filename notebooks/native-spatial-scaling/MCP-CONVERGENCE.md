# Native discovery connector parity

The original flagship is 151 runs, with scale transfer at 16,384 particles.
This separate regression repeats the same two-cycle policy using 1,024
particles, a 32×32 grid and 400 MD ticks, with no scale-transfer batch. It is
not a performance benchmark against the original runs.

## Reproduce

Use the existing `requirements-native-discovery.txt`, pinned source overlays
and provider build instructions in `README_native_discovery.md` on this branch.
Install the coordinated `viva-core:native/connector-convergence`,
`vivarium-workbench:native/recorded-investigation`, and
`viva-mcp:native/recorded-investigation` branches (core 0.0.20 is proposed,
not released). The test requires FastMCP; the Discovery Engine planner source
must contain Increment 4 and the native batch adapter. Use the source versions,
not an older released wheel missing the planner. From the notebook directory:

```bash
export VIVA_MCP_TEST_OUTPUT="$PWD/mcp-discovery-evidence"
python test_mcp_discovery.py
```

The output directory must not exist, so resuming old receipts cannot pass the
test. The local connector uses the shared canonical-plan execution contract,
a trusted model-specific native executor and actual Process Bigraph native
host with LAMMPS and Spatio-Flux modules. The hosted connector uses its standard
run_simulation / simulation_status / fetch_results tools, a real ComposeSession
HTTP client, a private loopback token, and an explicitly fixed test environment.
The fixture implements the compose-api wire endpoints and executes the exact
same native plan provider in a distinct directory. It does not alter the
production server, claim that a NativeExperimentBatch is registered in a real
compose-api environment, or exercise production authentication or job
provisioning. It performs four canonical batch submissions per connector;
the fixture is synchronous at HTTP POST, not a test of async SLURM latency.

The full trajectory and receipt texts travel back through MCP; the client
reconstructs their files only after checking SHA-256. The scientific driver
consumes the returned observed values, runs evaluation and synthesis, and
uses the first evidence fingerprint as the second question source. Seeds are
separate candidate and held-out sets. Both modes must execute each replicate
fresh. Results, paired hypotheses and evidence fingerprints must match.

`mcp-parity.json` records the actual local/hosted results, exact trajectory
parity, and HTTP paths. Cycle 2's contested predictions are a legitimate
scientific result, not a failure of software or proof of biological reality.
The scientific policy is authored; the test does not claim open-ended
hypothesis generation or actual physical experimentation.

Production follow-up: admit the native provider in actual compose-api
environments, publish the shared run identity and artifact contracts,
connect an operator deployment to ChatGPT, and wire the live Discovery
Engine's crank/apply persistence into the native executor. Do not confuse a
read-only archived campaign with resumable engine state.
