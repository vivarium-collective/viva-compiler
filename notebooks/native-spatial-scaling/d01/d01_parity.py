"""D01.1 -- the R2/C06 native parity gate, LAMMPS-free, macOS/CI-able.

One pinned spatial pilot (real spatio-flux reaction/diffusion/sense kernels +
a frozen-positions mock MD) is compiled through the real viva-compiler native
pipeline and run TWO ways on the same plan: the Python `Composite` executor and
the compiled native C host. The gate asserts they agree per-row and per-snapshot
within tolerance, that the conservation ledger holds, and that the build is
deterministic (stable realization_id / plan_id).

This is the C06 exit gate ("native Composite runs the pilot with no standalone
scheduler and no hidden reinterpretation; exact trajectory parity") on real
kernels -- the toy-doubler parity demo promoted to the spatial reference, minus
the LAMMPS/Linux dependency (that is D01.2).

Run:  python d01/d01_parity.py          (prints the gate result)
   or: pytest d01/d01_parity.py         (runs it as a test)
"""
import sys, shutil, json
from pathlib import Path
from hashlib import sha256

import numpy as np

HERE = Path(__file__).resolve().parent
NB = HERE.parent
sys.path.insert(0, str(NB))
import scale_model as sm  # the real model machinery (Params, faces, contracts, run/compare)
from mock_md import build_module as build_mock_md, prepare_manifest as md_manifest

from bigraph_schema.schema import Site
from bigraph_schema.checked import checked_tensor, checked_fill
from bigraph_schema.assembly import ReactionRule, Absent
from bigraph_schema.contract import ProcessContract
from process_bigraph.composite_spec import CompositeSpec
from viva_compiler import build
from viva_compiler.native import Provider, compile_native

BUILD = sm.BUILD   # share scale_model's build dir: sm.native_run looks for viva-host here
MOCK_MD_SO = BUILD / "libmockmd.so"
SPATIO_SO = BUILD / "libspatio.so"


def build_libraries():
    """Build the real spatio-flux .so + the mock MD .so + the native host (no LAMMPS)."""
    BUILD.mkdir(parents=True, exist_ok=True)
    _, spatio = sm.providers()          # (lammps_leaf, spatio_leaf) -- we use only spatio
    spatio.build_module(SPATIO_SO)
    build_mock_md(MOCK_MD_SO)
    sm.compile_host(BUILD / "viva-host")


def d01_compile(p, folder):
    """Mirror scale_model.compile_model, but wire MD to the frozen mock provider."""
    core = sm.core_for()
    folder = Path(folder).resolve(); folder.mkdir(parents=True, exist_ok=True)
    initial = p.initial()
    _, spatio = sm.providers()

    # Manifests: mock MD (frozen) + real spatio-flux for reaction/diffusion/sense.
    cfg = {"md": md_manifest(folder / "md.cfg", positions=initial["positions"], types=initial["types"])}
    for role in ("reaction", "diffusion", "sense"):
        cfg[role] = spatio.prepare_manifest(
            folder / (role + ".cfg"), role, grid=p.grid, count=p.n, length=p.L, dt=sm.DT,
            rates=(p.rate1, p.rate2),
            diffusion=(p.diffusion, p.diffusion * .75, p.diffusion * .6),
            max_dt=.1, gains=(p.gain, p.gain), total=float(initial["fields"].sum()))

    lib = {r: str((MOCK_MD_SO if r == "md" else SPATIO_SO).resolve()) for r in sm.CLASSES}
    fs = {r: sm.face(r, p.grid, p.n) for r in sm.CLASSES}

    def store_name(role, d, k):
        return {"md": "md_tick", "reaction": "reaction_tick", "diffusion": "diff_tick"}[role] \
            if d == "outputs" and k == "tick" else k

    types = {}
    for r, f in fs.items():
        for d, ports in f.items():
            for k, t in ports.items():
                types[store_name(r, d, k)] = sm.shape_type(*t)
    stores = {k: {"_type": t, "_default": initial[k].tolist() if isinstance(initial[k], np.ndarray) else initial[k]}
              for k, t in types.items()}
    world = checked_fill(core, checked_tensor({"stores": stores}, {r: Site() for r in sm.CLASSES}),
                         {r: {"_type": r + "_mechanism"} for r in sm.CLASSES})
    source = CompositeSpec(id="d01-spatial", name="D01 frozen-MD spatial pilot",
                           state={"world": world}, fidelity="real").to_document(core=core, emit=False)["state"]

    rules = []; bindings = {}; native = {}
    for r, cls in sm.CLASSES.items():
        role = "process" if r in ("md", "reaction") else "step"
        f = fs[r]
        config = {"grid": p.grid, "count": p.n, "library": lib[r], "manifest": str(cfg[r]), "block": p.block}
        edge = {"_type": role, "address": {"_type": "site", "_sort": cls.__name__}, "config": config,
                **{d: {k: ["stores", store_name(r, d, k)] for k in ports} for d, ports in f.items()}}
        if role == "process":
            edge["interval"] = p.interval
        rules.append(ReactionRule(redex={r: {"_type": r + "_mechanism"}, r + "_edge": Absent()},
                                  reactum={r + "_edge": edge}, label="elaborate " + r))
        sort = cls.__name__ + f"_{p.grid}_{p.n}"
        core.register_contract(sort, ProcessContract(summary=cls.contract.summary,
                                                     face=sm.typed(r, p.grid, p.n), coupling=cls.contract.coupling))
        edge["address"]["_sort"] = sort
        bindings["world/" + r + "_edge"] = {"handler": cls.__name__}
        native["local:" + cls.__name__] = Provider(lib[r], str(cfg[r]), f["inputs"], f["outputs"], sm.DT, ())

    # Pin provider + manifest CONTENT, keyed by basename so the plan_id is
    # independent of the build directory (ADR-A3 path-independence).
    pins = {**sm.PINS, "mock_md": "frozen-positions-v1",
            "native_provider_files": {r: sha256(Path(lib[r]).read_bytes()).hexdigest() for r in sm.CLASSES},
            "config_assets": {Path(x).name: sha256(Path(x).read_bytes()).hexdigest() for x in cfg.values()}}
    result = build(source, bindings, core, rules=rules,
                   abstract_types={r + "_mechanism" for r in sm.CLASSES},
                   store_semantics={("world", "stores", k): sm.sem(k) for k in stores}, source_pins=pins)
    if result.realization is None:
        raise RuntimeError(result.receipt.findings)
    scalar = ("conversion", "mass_error", "particle_count", "md_tick", "reaction_tick", "diff_tick")
    snaps = ("fields", "positions", "types", "occupancy", "control")
    np_plan = compile_native(result.realization, core, native, blocks=p.blocks,
                             observables={("world", "stores", k): k for k in scalar},
                             snapshots={("world", "stores", k): k for k in snaps})
    return core, result, np_plan, initial


# Two pinned 48-h-style scenarios (the plan asks for two). "base" is the mild
# default; "perturbed" drives a different point of the reaction/diffusion/feedback
# space so the kernels are exercised on more than one regime.
SCENARIOS = {
    "base":      dict(side=8, grid=8, blocks=3),
    "perturbed": dict(side=8, grid=8, blocks=3, seed=7, gain=1.5, diffusion=.04, rate1=.5, rate2=.2),
}
GOLDEN = HERE / "d01_golden.json"
ATOL = 1e-9          # absolute tolerance for the golden regression lock (arch-robust)


def _parity_record(name, out):
    """Compile one scenario with the mock MD, run native vs Python on the same
    plan, assert parity + conservation + deterministic rebuild, and return a
    compact, arch-robust record for the golden drift-lock."""
    p = sm.Params(**SCENARIOS[name])
    out = Path(out); out.mkdir(parents=True, exist_ok=True)

    # Deterministic rebuild in place: same inputs -> same realization_id/plan_id (ADR-A3).
    _, r1, plan1, _ = d01_compile(p, out / "model")
    core, result, np_plan, initial = d01_compile(p, out / "model")
    pid1, pid = plan1.receipt()["plan_id"], np_plan.receipt()["plan_id"]
    assert pid1 == pid, (name, pid1, pid)
    assert r1.realization.id == result.realization.id, name

    # Same plan, two engines.
    an, sn, _, _ = sm.native_run(p, np_plan, out / "native")
    ap, sp, _, _ = sm.python_run(p, core, result, np_plan, out / "python", initial)
    total = float(initial["fields"].sum())

    # (1) per-snapshot array parity; (2) per-row scalar + conservation ledger.
    array_err = max(float(np.max(np.abs(sn[k] - sp[k]))) for k in sn)
    for a, b in zip(an, ap):
        assert a["ticks"] == b["ticks"], (name, a["ticks"], b["ticks"])
        assert a["particle_count"] == b["particle_count"] == p.n, name
        assert abs(a["conversion"] - b["conversion"]) < 1e-9, name
        assert max(a["mass_error"], b["mass_error"]) < 1e-8 * total, name   # conservation
    assert array_err < 1e-8, (name, array_err)

    fields = sn["fields"].reshape(3, -1)
    return {
        "plan_id": pid,
        "realization_id": result.realization.id,
        "native_vs_python_array_error": array_err,
        "relative_mass_error": max(x["mass_error"] for x in an) / total,
        "conversion": [round(float(x["conversion"]), 12) for x in an],      # per block
        "field_component_sums": [round(float(fields[c].sum()), 9) for c in range(3)],
    }


def _check_golden(name, rec, golden):
    """Catch ABSOLUTE drift: both engines could move together (a kernel change),
    which native-vs-python parity alone would miss. Compare against the committed
    reference trajectory within tolerance."""
    g = golden[name]
    assert len(rec["conversion"]) == len(g["conversion"]), (name, "trajectory length")
    for i, (a, b) in enumerate(zip(rec["conversion"], g["conversion"])):
        assert abs(a - b) <= ATOL, (name, "conversion drift at block", i, a, b)
    for c, (a, b) in enumerate(zip(rec["field_component_sums"], g["field_component_sums"])):
        assert abs(a - b) <= 1e-6 * max(1.0, abs(b)), (name, "field-sum drift", c, a, b)
    assert rec["plan_id"] == g["plan_id"], (name, "plan_id drift", rec["plan_id"], g["plan_id"])


def run_gate(bless=False, verbose=True):
    if not (shutil.which("g++") and shutil.which("gcc")):
        raise RuntimeError("native toolchain (gcc/g++) missing")
    out = HERE / "evidence" / "d01"; out.mkdir(parents=True, exist_ok=True)
    build_libraries()

    records = {name: _parity_record(name, out / name) for name in SCENARIOS}

    if bless:
        GOLDEN.write_text(json.dumps(records, indent=2, sort_keys=True) + "\n")
        print(f"blessed golden -> {GOLDEN}")
        return records

    golden = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else None
    if verbose:
        print("=" * 68)
        print("D01.1 native-vs-Python parity gate  (frozen-MD, real spatio-flux kernels)")
        print("=" * 68)
    for name, rec in records.items():
        if golden is not None:
            _check_golden(name, rec, golden)          # absolute drift-lock
        if verbose:
            tag = "parity + golden" if golden is not None else "parity (no golden yet)"
            print(f"  [{name:9}] grid {SCENARIOS[name]['grid']}  "
                  f"native-vs-python {rec['native_vs_python_array_error']:.1e}  "
                  f"mass_err {rec['relative_mass_error']:.1e}  "
                  f"conv[-1] {rec['conversion'][-1]:.6f}  -> {tag}")
    if verbose:
        if golden is None:
            print("  (no d01_golden.json; run with --bless to record the reference)")
        else:
            print("  >>> PARITY + ABSOLUTE DRIFT-LOCK HOLD across both scenarios, no LAMMPS")
    return records


def test_d01_spatial_parity():
    recs = run_gate(verbose=False)
    assert GOLDEN.exists(), "d01_golden.json must be committed (run --bless once)"
    for name, rec in recs.items():
        assert rec["native_vs_python_array_error"] < 1e-8, name
        assert rec["relative_mass_error"] < 1e-8, name


if __name__ == "__main__":
    import sys
    run_gate(bless="--bless" in sys.argv)
