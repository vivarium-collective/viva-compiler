"""Comm-bound upper-bound benchmark for native composite execution.

WHAT THIS MEASURES — and what it does NOT.
Native lowering runs the SAME compiled provider .so (liblammps.so, libspatio.so)
that the Python Composite path runs; the physics kernel is byte-identical in both.
So the ONLY thing native execution removes is the Python per-barrier scheduler +
public-store marshalling overhead. This script isolates that overhead from kernel
cost to map (a) the best-case speedup and (b) exactly where it collapses to ~1.0x.
It does NOT make any simulator faster, and the headline number here is an
executor-overhead ceiling, not a simulator speedup. Parity (max array error ~0)
is asserted by scale_model.compare on every trial — same .so both paths.

Experiment A — barrier GRANULARITY (the clean isolation).
  Hold per-tick kernel work AND store size fixed; hold total kernel work fixed
  (total MD ticks T = blocks * block). Refine the barrier granularity: block in
  {1,2,...}, blocks = T // block. Finer granularity pays the per-barrier Python
  cost more times per unit of kernel work -> native advantage grows. Coarse ->
  the overhead amortizes -> speedup -> 1.0x. This varies the comm/compute ratio
  WITHOUT changing the kernel, so it reads the crossover directly.

Experiment B — STORE size at fixed fine granularity.
  Grow the marshalled store (grid/side) with block small. NOTE this is NOT a clean
  isolation: enlarging the grid grows the kernel (particles = side^2, diffusion
  grid^2) too. It shows the combined effect, as a cross-check on A.

PRECONDITION: the native providers must already be built exactly as scale_model /
benchmark require (BUILD/viva-host, liblammps.so, libspatio.so). LINUX host only
(dlopen/.so). Single-thread recommended, matching the pilot:
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python comm_bound_benchmark.py [out_dir]

Emits <out>/comm-bound-results.json and prints two tables + the crossover.
UNVERIFIED by its author on a Linux host at write time — run the baseline
scale_model/benchmark sweep first to confirm the native build works, then this.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

from scale_model import Params, compare


def _median_trials(tag, *, side, grid, blocks, block, seeds, reps=6, out):
    """Two variances kept separate, because they answer different questions:

    * TIMING noise -- `reps` repeated runs at ONE fixed seed (``seeds[0]``), so the
      physics is identical and only wall-clock jitter (GC, scheduler, cold dlopen)
      varies. ``speedup_stdev`` / the CI half-width come from these: this is what
      lets us locate a crossover with confidence.
    * PHYSICS robustness -- the remaining seeds, one shot each, guard against a
      result that is an artifact of one random initial condition. They are NOT a
      timing CI (changing the seed changes the workload), so they are reported
      only as a min/max envelope and folded into the parity check.

    Run order is alternated to cancel first-vs-second ordering bias.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fixed = seeds[0]
    timing = []
    for k in range(reps):
        p = Params(side=side, grid=grid, blocks=blocks, block=block, seed=fixed)
        order = "native-first" if k % 2 == 0 else "python-first"
        timing.append(compare(p, out / f"{tag}_s{side}_blk{block}_nb{blocks}_rep{k}", order=order))
    physics = []
    for j, seed in enumerate(seeds[1:]):
        p = Params(side=side, grid=grid, blocks=blocks, block=block, seed=seed)
        order = "native-first" if j % 2 == 0 else "python-first"
        physics.append(compare(p, out / f"{tag}_s{side}_blk{block}_nb{blocks}_seed{seed}", order=order))
    speedups = [t["speedup"] for t in timing]          # fixed seed -> timing CI
    allt = timing + physics
    sd = statistics.stdev(speedups) if len(speedups) > 1 else 0.0
    nat_med = statistics.median(t["native_seconds"] for t in timing)
    return {
        "side": side, "grid": grid, "blocks": blocks, "block": block,
        "total_ticks": blocks * block, "particles": side * side, "field_values": 3 * grid * grid,
        # Dimensionless comm/compute proxy for THIS sweep (barriers per tick = 1/block),
        # plus the measured per-tick kernel cost that dimensionalizes it -- so the
        # crossover can be read against the ratio, not just this one kernel size.
        "barriers_per_tick": blocks / (blocks * block),
        "native_seconds_per_tick": nat_med / (blocks * block),
        "speedup_median": statistics.median(speedups),
        "speedup_stdev": sd,
        "speedup_ci95_halfwidth": 1.96 * sd / (len(speedups) ** 0.5) if len(speedups) > 1 else 0.0,
        "speedup_seed_min": min(t["speedup"] for t in allt),
        "speedup_seed_max": max(t["speedup"] for t in allt),
        "native_seconds_median": nat_med,
        "python_seconds_median": statistics.median(t["python_seconds"] for t in timing),
        "compile_seconds_median": statistics.median(t["compile_seconds"] for t in timing),
        "max_array_error": max(max(t["max_array_error"].values()) for t in allt),
        "timing_reps": len(timing), "physics_seeds": len(physics),
    }


def experiment_a_granularity(out, *, grid=128, total_ticks=256,
                             blocks_values=(1, 2, 4, 8, 16, 32, 64, 128, 256),
                             seeds=(201, 202, 203), reps=6):
    """Fixed per-tick kernel + fixed (large) store; refine barrier granularity."""
    side = grid
    rows = []
    for nb in blocks_values:
        if total_ticks % nb:
            continue  # keep total kernel work exactly constant
        block = total_ticks // nb
        if block < 1:
            continue
        rows.append(_median_trials("A", side=side, grid=grid, blocks=nb, block=block,
                                    seeds=seeds, reps=reps, out=Path(out) / "A"))
    return rows


def experiment_b_store_size(out, *, block=2, blocks=16,
                            sides=(16, 32, 64, 128, 256), seeds=(201, 202, 203), reps=6):
    """Fixed fine granularity; grow the marshalled store (store AND kernel grow)."""
    rows = []
    for side in sides:
        rows.append(_median_trials("B", side=side, grid=side, blocks=blocks, block=block,
                                   seeds=seeds, reps=reps, out=Path(out) / "B"))
    return rows


def crossover_block(rows):
    """Finest barrier (smallest block) from which native has collapsed to <=1.0x
    and STAYS there for every coarser barrier. Requiring the collapse to persist
    guards against a single noisy dip tripping the crossover early -- with the
    fixed-seed CI now reported, a lone point within noise of 1.0 should not count."""
    ordered = sorted(rows, key=lambda r: r["block"])  # fine -> coarse; speedup decreases
    for i, r in enumerate(ordered):
        if all(q["speedup_median"] <= 1.0 for q in ordered[i:]):
            return r["block"]
    return None


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "comm-bound-out")
    out.mkdir(parents=True, exist_ok=True)
    # discard a warm-up trial (import/JIT/allocation), as the pilot sweep does
    compare(Params(side=8, grid=8, blocks=3, block=8, seed=90), out / "warmup")

    a = experiment_a_granularity(out)
    b = experiment_b_store_size(out)
    result = {
        "description": ("Comm-bound upper bound for native composite execution. Speedup is executor "
                        "overhead only: the SAME provider .so runs in both the Python-Composite and "
                        "native-host paths, so this is not a simulator speedup. python_seconds and "
                        "native_seconds are both compute-only (output serialization excluded from both "
                        "timed spans). speedup_stdev/ci95 are timing noise at a FIXED seed; the seed "
                        "min/max envelope is physics robustness, not a timing CI. The crossover is read "
                        "against barriers_per_tick but its absolute value is specific to this kernel's "
                        "native_seconds_per_tick -- a cheaper/costlier per-barrier kernel shifts it."),
        "experiment_a_granularity": a,
        "experiment_b_store_size": b,
        "crossover_block_A": crossover_block(a),
    }
    (out / "comm-bound-results.json").write_text(json.dumps(result, indent=2))

    def table(title, rows, xkey):
        print("\n" + title)
        print(f"{'blocks':>7} {'block':>6} {'b/tick':>8} {'particles':>10} "
              f"{'speedup':>9} {'±95ci':>7} {'nat_s':>8} {'py_s':>8} {'maxerr':>9}")
        for r in sorted(rows, key=lambda r: r[xkey]):
            print(f"{r['blocks']:>7} {r['block']:>6} {r['barriers_per_tick']:>8.4f} {r['particles']:>10} "
                  f"{r['speedup_median']:>9.3f} {r['speedup_ci95_halfwidth']:>7.3f} "
                  f"{r['native_seconds_median']:>8.3f} {r['python_seconds_median']:>8.3f} {r['max_array_error']:>9.1e}")

    table("Experiment A - barrier granularity (fixed kernel + store; refine barriers)", a, "block")
    table("Experiment B - store size (fixed fine granularity; kernel grows too)", b, "side")
    co = result["crossover_block_A"]
    ktick = statistics.median(r["native_seconds_per_tick"] for r in a) if a else float("nan")
    print(f"\nCrossover (A, grid=128, T=256 ticks; kernel ~{ktick:.2e}s/tick): native speedup stays "
          f"<=1.0x from block = {co} ticks/barrier and coarser." if co else
          "\nCrossover (A): native still >1.0x across the whole granularity range tested.")
    print("  NB this crossover is specific to this kernel's per-tick cost; read speedup against "
          "barriers_per_tick to transfer it to another composite.")
    all_err = max(r["max_array_error"] for r in a + b) if (a + b) else float("nan")
    print(f"Parity: max array error across all trials = {all_err:.1e} (must be ~0; same .so both paths).")


if __name__ == "__main__":
    main()
