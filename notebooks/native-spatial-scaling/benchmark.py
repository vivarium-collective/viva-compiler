"""Paired full-graph benchmarks: identical ABI modules in real Composite and C++ host."""
from scale_model import *
import statistics
def sweep(out="evidence/sweep",sizes=(16,32,64,128),replicates=3,blocks=16):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    warm=compare(Params(8,8,seed=90,blocks=3),out/"warm")
    rows=[]
    for size in sizes:
        for j in range(replicates):
            p=Params(side=size,grid=size,seed=201+j,blocks=blocks)
            result=compare(p,out/f"{size}-{j}",order="native-first" if j%2==0 else "python-first")
            rows.append(result)
            print(size,j,"native",round(result["native_seconds"],4),"python",round(result["python_seconds"],4),
                  "speedup",round(result["speedup"],2),"field_error",result["max_array_error"]["fields"],flush=True)
            (out/"runs.json").write_text(json.dumps(rows,indent=2))
    summary=[]
    for size in sizes:
        r=[x for x in rows if x["parameters"]["side"]==size]
        med=lambda k:statistics.median(x[k] for x in r)
        summary.append({"side":size,"particles":size**2,"grid_cells":size**2,"field_values":3*size**2,"replicates":len(r),
             "native_seconds":med("native_seconds"),"python_seconds":med("python_seconds"),"median_paired_speedup":med("speedup"),
             "native_total_seconds":med("native_total_seconds"),"python_total_seconds":med("python_total_seconds"),
             "compile_seconds":med("compile_seconds"),"max_relative_mass_error":max(x["relative_mass_error"] for x in r),
             "max_array_error":max(max(x["max_array_error"].values()) for x in r),"conversion":med("conversion")})
    result={"design":{"blocks":blocks,"md_steps":blocks*BLOCK,"trial_seeds":[201+i for i in range(replicates)],
        "scope":"same exact native provider libraries; Python uses real Composite with ABI bridge, C++ native host; scalar output per barrier, final full snapshot; warm-up excluded; common compile time separate",
        "order":"alternating paired trials","threads":1},"scales":summary,"runs":rows}
    (out/"summary.json").write_text(json.dumps(result,indent=2));return result
if __name__=="__main__":
    import sys
    sizes=tuple(map(int,sys.argv[1:])) or (16,32,64,128)
    print(json.dumps(sweep(sizes=sizes)["scales"],indent=2))
