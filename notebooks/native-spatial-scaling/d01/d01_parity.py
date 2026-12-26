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
import sys, shutil, tempfile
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


def run_gate(p=None, out=None, verbose=True):
    if not (shutil.which("g++") and shutil.which("gcc")):
        raise RuntimeError("native toolchain (gcc/g++) missing")
    p = p or sm.Params(side=8, grid=8, blocks=3)
    out = Path(out or (HERE / "evidence" / "d01")); out.mkdir(parents=True, exist_ok=True)
    build_libraries()

    # Rebuild in place to prove the build is a deterministic function of its
    # inputs: same source + pins -> same realization_id and plan_id (ADR-A3).
    _, r1, plan1, _ = d01_compile(p, out / "model")
    core, result, np_plan, initial = d01_compile(p, out / "model")
    pid1, pid = plan1.receipt()["plan_id"], np_plan.receipt()["plan_id"]
    assert pid1 == pid, (pid1, pid)
    assert r1.realization.id == result.realization.id

    # Run the SAME plan two ways (native host vs Python Composite) and compare.
    an, sn, _, _ = sm.native_run(p, np_plan, out / "native")
    ap, sp, _, _ = sm.python_run(p, core, result, np_plan, out / "python", initial)
    total = float(initial["fields"].sum())

    # (1) per-snapshot array parity; (2) per-row scalar + conservation ledger.
    err = {k: float(np.max(np.abs(sn[k] - sp[k]))) for k in sn}
    for a, b in zip(an, ap):
        assert a["ticks"] == b["ticks"], (a["ticks"], b["ticks"])
        assert a["particle_count"] == b["particle_count"] == p.n
        assert abs(a["conversion"] - b["conversion"]) < 1e-9
        assert max(a["mass_error"], b["mass_error"]) < 1e-8 * total   # conservation ledger
    assert max(err.values()) < 1e-8, err

    max_array_error = max(err.values())
    rel_mass = max(x["mass_error"] for x in an) / total
    summary = {"max_array_error": max_array_error, "per_snapshot_error": err,
               "relative_mass_error": rel_mass, "conversion": an[-1]["conversion"],
               "realization_id": result.realization.id, "plan_id": pid,
               "blocks": p.blocks, "grid": p.grid, "particles": p.n}
    if verbose:
        print("=" * 64)
        print("D01.1 native-vs-Python parity gate  (frozen-MD, real spatio-flux kernels)")
        print("=" * 64)
        print(f"  grid {p.grid}x{p.grid}   particles {p.n}   blocks {p.blocks}")
        print(f"  realization_id : {result.realization.id[:34]}  (stable on rebuild)")
        print(f"  plan_id        : {pid[:34]}  (stable on rebuild)")
        print(f"  per-snapshot max |native - python| : {max_array_error:.3e}   (< 1e-8)")
        print(f"  conversion (final, both engines)   : {an[-1]['conversion']:.6f}")
        print(f"  max mass_error / total fields      : {rel_mass:.3e}   (conservation)")
        print(f"  >>> PARITY HOLDS on real spatio-flux kernels, no LAMMPS")
    return summary


def test_d01_spatial_parity():
    s = run_gate(verbose=False)
    assert s["max_array_error"] < 1e-8
    assert s["relative_mass_error"] < 1e-8


if __name__ == "__main__":
    run_gate()
