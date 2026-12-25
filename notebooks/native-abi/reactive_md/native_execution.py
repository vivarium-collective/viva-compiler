"""Model → checked realization → native provider binding → executable graph."""
from dataclasses import asdict
from pathlib import Path
import json,csv,re
from viva_compiler.native import Provider,compile_native
from process_bigraph.native import execute
from .model import Parameters,build_model,write_native_input,INTS,FLOATS

NATIVE=Path(__file__).resolve().parents[1]/"native"/"build"
def lower_native(p:Parameters, directory, blocks):
    directory=Path(directory).resolve()
    c,source,b=build_model(p)
    directory.mkdir(parents=True,exist_ok=True)
    script=write_native_input(p,directory/"input")
    scalar={k:("i64",()) for k in INTS}
    real={k:("f64",()) for k in FLOATS}
    providers={
      "local:LammpsReactiveMD":Provider(str(NATIVE/"libviva_lammps.so"),str(script),{},
        {**scalar,**real,"positions":("f64",(p.n,3))},p.dt,tuple(str(f) for f in sorted(script.parent.iterdir()) if f!=script)),
      "local:ReactionLedger":Provider(str(NATIVE/"libviva_ledger.so"),"",scalar,{"bound_fraction":("f64",())},p.dt)
    }
    plan=compile_native(b.realization,c,providers,blocks=blocks,observables={
        ("world","observables",k):k for k in (*INTS,*FLOATS,"bound_fraction") if k!="ticks"})
    return c,source,b,plan

def run_native(p,directory,blocks=30):
    c,source,b,plan=lower_native(p,directory,blocks)
    directory=Path(directory)
    trajectory=execute(NATIVE/"viva-host",plan,directory)
    with trajectory.open() as f:
        rows=[{**{k:int(r[k]) for k in (*INTS,)},**{k:float(r[k]) for k in (*FLOATS,"bound_fraction")},"time":int(r["ticks"])*p.dt} for r in csv.DictReader(f)]
    assert len(rows)==blocks and rows[-1]["ticks"]==blocks*p.block
    assert all(r["atoms"]==p.n and r["bonds"]==r["formed"]-r["broken"] and 0<=r["bound_fraction"]<=1 for r in rows)
    sec=float(re.search(r"execution_seconds=(\S+)",(directory/"native.log").read_text()).group(1))
    # Store the full immutable realization and separate build receipt.
    (directory/"build-receipt.json").write_text(json.dumps(asdict(b.receipt),indent=2))
    (directory/"realization.json").write_text(b.realization.payload)
    return {"params":asdict(p),"rows":rows,"seconds":sec,"realization_id":b.realization.id,
            "receipt":asdict(b.receipt),"plan":json.loads((directory/"plan-receipt.json").read_text()),"contract_checks":blocks*3}
