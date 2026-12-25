"""Equal-readout, warmed provider-boundary benchmark (not native scheduler)."""
from model import Parameters,run,replace,np,Path
import json,time
def benchmark():
    warm=run(Parameters(),blocks=3,backend="abi");rows=[]
    for i,seed in enumerate((801,802,803)):
        res={}
        for target in (("abi","package") if i%2==0 else ("package","abi")):
            start=time.perf_counter()
            r=run(replace(Parameters(),seed=seed),blocks=8,backend=target)
            total=time.perf_counter()-start;res[target]=r
            rows.append({"seed":seed,"backend":target,"order":i,"execution_seconds":r["seconds"],"total_seconds":total,"conversion":r["frames"][-1]["conversion"]})
        assert max(abs(a["conversion"]-b["conversion"]) for a,b in zip(res["abi"]["frames"],res["package"]["frames"]))<1e-9
    return {"rows":rows,"median":{t:{k:float(np.median([r[k] for r in rows if r["backend"]==t])) for k in ("execution_seconds","total_seconds")} for t in ("abi","package")},"scope":"Warm-up excluded; 3 paired trials, same 8 barriers and full readout; Python scheduler and RR/Spatio on both paths; no production speedup claim."}
if __name__=="__main__":
    Path("evidence").mkdir(exist_ok=True); Path("evidence/benchmark.json").write_text(json.dumps(benchmark(),indent=2))
