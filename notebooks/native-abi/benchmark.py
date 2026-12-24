from dataclasses import replace
from pathlib import Path
from time import perf_counter
import json,numpy as np
from viva_compiler import materialize,plan
from reactive_md.model import Parameters,build_model,LammpsKernel,run_model,SCALARS
from reactive_md.native_execution import run_native

def benchmark(out="evidence/benchmark"):
    out=Path(out);out.mkdir(exist_ok=True,parents=True)
    results=[]
    for side,block in [(4,10),(4,100),(6,100),(10,100)]:
        p=Parameters(side=side,block=block,seed=137)
        blocks=1000//block
        # Direct LAMMPS via Python wrapper: same scalar observations, no positions.
        direct=LammpsKernel(p)
        start=perf_counter();rows=[]
        try:
            for _ in range(blocks):rows.append(direct.advance(snapshots=False))
            direct_time=perf_counter()-start
        finally:direct.close()
        # Warm setup for wrapper; existing Python Composite must materialize the
        # public absolute position store each barrier. All timing excludes setup.
        c,_,b=build_model(p);comp=materialize(b.realization,plan(b.realization,scheduler="heap"),c)
        inst=comp.edge_paths[("world","engine")]["instance"];inst.kernel=LammpsKernel(p)
        start=perf_counter();prows=[]
        try:
            for _ in range(blocks):
                comp.run(p.interval);o=comp.state["world"]["observables"]
                prows.append({k:float(o[k]) for k in SCALARS})
            python_time=perf_counter()-start
        finally:inst.close()
        native=run_native(p,out/f"n{p.n}-b{block}",blocks)
        nr=native["rows"]
        err=max(abs(float(x[k])-float(y[k])) for x,y in zip(nr,rows) for k in SCALARS)
        pb_err=max(abs(float(x[k])-float(y[k])) for x,y in zip(nr,prows) for k in SCALARS)
        assert err<1e-9 and pb_err<1e-9
        results.append({"atoms":p.n,"block":block,"total_steps":1000,"barriers":blocks,
          "native_seconds":native["seconds"],"direct_python_lammps_seconds":direct_time,
          "python_composite_seconds":python_time,"max_native_direct_error":err,"max_native_pbg_error":pb_err,
          "native_vs_python_composite":python_time/native["seconds"],
          "direct_vs_native":direct_time/native["seconds"]})
        print(results[-1],flush=True)
    (out/"benchmark.json").write_text(json.dumps(results,indent=2))
    return results

if __name__=="__main__":benchmark()
