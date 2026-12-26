# D01 — the native spatial parity gate

D01 is the R2 exit-gate (per the Core-first PBML migration plan): *prove the
vertical slice on the spatial tissue model* — a native build of the spatial
pilot reproduces the authoritative Python `Composite` executor, with a
conservation ledger, before whole-trajectory comparison.

This directory holds **D01.1**, the first PR-sized slice: the parity gate made
**LAMMPS-free so it runs on macOS and in ordinary CI**.

## What D01.1 proves

One pinned spatial pilot — the **real spatio-flux** reaction / diffusion / sense
kernels (`libspatio.so`, built from `spatio_flux/native/module.cpp`) plus a
**frozen-positions mock MD** standing in for LAMMPS — is compiled through the real
viva-compiler native pipeline (`build` → `compile_native`) and run two ways on the
*same* plan:

- the Python `Composite` executor, and
- the compiled native C host (`viva-host`).

The gate asserts, across **two pinned scenarios** (`base`, `perturbed`), that they
agree **per-row** (ticks, particle count, conversion) and **per-snapshot**
(`fields/positions/types/occupancy/control`, byte-level), that the **conservation
ledger** holds (`mass_error / Σfields`), and that the build is **deterministic**
(stable `realization_id` / `plan_id` on rebuild). Observed on macOS (grid 8×8):
per-snapshot error `0.0`, relative mass error `~1e-16`.

It also carries a committed **golden drift-lock** (`d01_golden.json`): the reference
conversion trajectory, field-component sums and `plan_id`, compared within tolerance.
Native-vs-Python parity alone cannot catch a kernel change that moves *both* engines
together; the golden does. Re-bless it deliberately with `python d01/d01_parity.py
--bless` when the kernels or model are intentionally changed.

This is the C06 exit gate — *"native Composite runs the pilot with no standalone
scheduler and no hidden reinterpretation; exact trajectory parity"* — on real
kernels, i.e. the toy-doubler parity demo promoted to the spatial reference.

## Why mock the MD

The viva-lammps native provider links libLAMMPS (`-llammps`,
`<lammps/library.h>`), so the MD role genuinely needs Linux + a LAMMPS build.
`mock_md_module.cpp` holds the initial positions/types fixed and advances only the
clock — fully deterministic, so native and Python present identical positions. It
exercises the whole 4-stage coupled tick (MD → sense → reaction → diffusion), the
barrier schedule, and conservation, with **no MD dynamics**. Real MD dynamics are
**D01.2** (below).

## Run

```bash
python d01/d01_parity.py        # prints the gate result
pytest  d01/d01_parity.py       # runs it as a test
```

Needs `gcc`/`g++`; skips cleanly if absent. Depends on the native branches of
process-bigraph, viva-compiler, bigraph-schema (core-pilot) and spatio-flux
(`pbml/native-explicit-spatial-provider`), installed editable.

## Files

| File | Role |
|---|---|
| `mock_md_module.cpp` | frozen-positions MD provider (C ABI, `viva_module.h`) |
| `mock_md.py` | builds the mock `.so` + writes its manifest |
| `d01_parity.py` | compiles the pilot with the mock MD, runs native vs Python, asserts parity + conservation + determinism |

## Roadmap

- **D01.1 (here)** — LAMMPS-free parity gate on real spatio-flux kernels, macOS/CI.
- **D01.2** — reinstate the real LAMMPS MD role behind a **Linux CI leg** (build
  `liblammps.so` from `viva-lammps` `pbml/native-lammps-provider`); restore the
  full 4-role model.
- **D01.3** — grow to the fuller **7-stage tissue model** (tumor / macrophage /
  fibroblast; Sense · Demand · Exchange · Physiology · Mechanics · Fate · Transport)
  + a second 48-h scenario + the reference conservation numbers; promote from this
  benchmark folder to a pinned reference fixture feeding the R2 release gate.
