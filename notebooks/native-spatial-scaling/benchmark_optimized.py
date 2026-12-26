"""Matched legacy full-state compilation versus reusable binary-bound template."""
from scale_model import *
from dataclasses import replace
from time import perf_counter
import statistics
def bench(out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for side,blocks,block in [(64,80,10),(128,16,50),(256,8,50)]:
        p=Params(side=side,grid=side,seed=777,blocks=blocks,block=block)
        folder=out/str(side);folder.mkdir(exist_ok=True)
        t0=perf_counter();core,result,old,legacy_compile,i=compile_model(p,folder/"legacy/assets")
        legacy_prepare=perf_counter()-t0
        t0=perf_counter();_,structural,template,template_compile,_=compile_model(p,deferred=True)
        template_build=perf_counter()-t0
        t0=perf_counter();new,_=bind_template(p,template,folder/"optimized/assets",out/"initial-assets")
        bind=perf_counter()-t0
        ar,sr,tr,er=native_run(p,old,folder/"legacy/native")
        an,sn,tn,en=native_run(p,new,folder/"optimized/native")
        # Compare the two transfer policies within the same binary-asset plan as well.
        af,sf,tf,ef=native_run(p,replace(new,transfer="freeze"),folder/"frozen/native")
        assert ar==an==af
        err={k:float(np.max(np.abs(sr[k]-sn[k]))) for k in sr}
        assert max(err.values())==0 and all(np.array_equal(sn[k],sf[k]) for k in sn)
        rec=lambda d:json.loads((folder/d/"native/plan-receipt.json").read_text())
        oldr=rec("legacy");newr=rec("optimized");fr=rec("frozen")
        line={"particles":p.n,"grid":side,"blocks":blocks,"ticks":blocks*block,
          "legacy_compile_s":legacy_compile,"legacy_prepare_s":legacy_prepare,"template_compile_s":template_compile,"template_build_s":template_build,"bind_s":bind,
          "legacy_native_s":tr,"optimized_native_s":tn,"freeze_binary_native_s":tf,"legacy_total_run_s":er,"optimized_total_run_s":en,"freeze_binary_total_run_s":ef,
          "legacy_realization_bytes":len(result.realization.payload.encode()),"template_realization_bytes":len(structural.realization.payload.encode()),
          "legacy_plan_bytes":(folder/"legacy/native/execution.plan").stat().st_size,"optimized_plan_bytes":(folder/"optimized/native/execution.plan").stat().st_size,
          "frozen_metrics":fr["transfer_metrics"],"optimized_metrics":newr["transfer_metrics"],
          "legacy_metrics":oldr["transfer_metrics"],"max_array_error":err,
          "template_id":template.id,"plan_id":newr["plan_id"],"execution_id":newr["execution_id"],
          "relative_mass_error":max(r["mass_error"] for r in an)/i["fields"].sum()}
        rows.append(line);(out/"summary.json").write_text(json.dumps(rows,indent=2))
        (folder/"structural-realization.json").write_text(structural.realization.payload)
        print(json.dumps(line),flush=True)
    return rows
if __name__=="__main__":bench(HERE/"evidence/benchmark")
