import nbformat as n
from nbformat.v4 import new_notebook,new_code_cell as c,new_markdown_cell as m
cells=[
m("""# Spatial reactive catalysts — closing a discovery cycle
**Vivarium / Process Bigraph / Discovery Engine** · Executed flagship integration study

Can substrate-directed motion of mobile catalysts accelerate conversion of a substrate compared with passive thermal motion? We model a spatially structured reaction–diffusion field coupled bidirectionally to molecular dynamics, use the actual Discovery Engine to select experiments, and return the evidence to a second cycle.

**Scope:** synthetic reduced-unit benchmark, not new biological evidence. Existing simulator packages are exercised, not replaced. The native C ABI is used for the resident molecular dynamics provider during prediction search; the existing viva-lammps plugin path is the held-out execution target."""),
c("""from pathlib import Path
import gzip,json,numpy as np,matplotlib.pyplot as plt
from matplotlib.colors import Normalize
plt.rcParams.update({"figure.dpi":100,"axes.spines.top":False,"axes.spines.right":False,"font.size":10})
E=Path("published-evidence") if Path("published-evidence").is_dir() else Path("evidence")
def load(file):
    return json.loads(gzip.open(E/file,"rt").read()) if file.endswith(".gz") else json.loads((E/file).read_text())
s=load("summary.json.gz")
c1,c2=s["cycles"]
print(f"{s['run_count']} compiled simulations · {len(s['cycles'])} completed cycles")
print("Maximum A+B conservation error:",f"{s['max_mass_error']:.3e}")
print("ABI/package parity:",s["parity"])"""),
m("""## Model architecture
There are 64 particles in a periodic 8 × 8 box and a 6 × 6 field of equal-volume cells. Particle occupancy determines reaction rates; substrate gradients determine forces on catalyst particles. This is a genuinely bidirectional coupled model, not independent simulations.

```text
                   ┌── positions ──► occupancy ──┐
LAMMPS (MD)        │                              ▼
resident state     │     A,B ──► RoadRunner reaction ──► Spatio-Flux diffusion
       ▲           │                              │
       └──── force ◄──────── substrate gradient ◄─┘
```

At barrier t, both Process Bigraph processes read the previous committed snapshot. The chemistry adapter applies mass action followed by periodic diffusion, and writes the next field and force; MD advances using previous force. The pair commits at the same barrier. All rates and model time are in reduced units.

The scientific model is constructed with checked tensor/fill and contextual rewrites, then bound to two contract-sorted implementation sites. The following actual execution receipt identifies the resulting model and implementation."""),
c("""receipts=load("build-receipts.json.gz")
realizations=load("realizations.json.gz")
key="verification/parity/abi"
r=receipts[key]
doc=realizations[key]["state"]["world"]
print("Realization:",r["realization_id"])
print("Build status:",r["status"])
for op in r["trace"]:
    print(op.get("operation"), op.get("path"), op.get("label",op.get("handler","")))
for edge in ("md","rd"):
    x=doc[edge]
    print(edge, x["address"], "inputs",list(x["inputs"]),"outputs",list(x["outputs"]))
print("Findings:",r["findings"])"""),
m("""## 1. Question → 2. Hypothesize
We contrast a feedback force proportional to the first spatial Fourier harmonic of the substrate gradient against a zero-feedback mechanism. Both preserve catalyst number and use the same mass-action reaction and diffusion. The actual engine validates the hypothesis proposal records; the initial proposals declare feasibility bounds, and the quantitative discriminating predictions are obtained by running the model.

## 3. Model
The engine issues a ModelBuildRequest for MD, mass action, diffusion and feedback coupling. The trusted acquisition policy binds existing packages to the checked realization. Both scientific mechanisms have version IDs, while each realization also pins the backend and parameter values."""),
c("""mo=load("cycle-1/model-operation.json")
print(c1["question"]["question"])
for mechanism,route in mo["routes"].items():
    print(mechanism, "->", route["route"], route["component"])
for h in load("cycle-1/hypotheses.json")["hypotheses"]:
    print(h["id"],h["statement"])
print("Model versions:",[v["id"] for v in mo["model_versions"].values()])"""),
m("""## Spatial simulation — examine the actual trajectories
These are the held-out runs from seed 601, not rendered illustrations. Color is substrate concentration on the grid; white-black points are catalyst positions from LAMMPS. Feedback concentrates catalysts near substrate and accelerates its consumption. Time shown in reduced units."""),
c("""fig,axs=plt.subplots(2,4,figsize=(11,5.8),layout="constrained",sharex=True,sharey=True)
snap=c1["snapshots"]
vmax=max(np.max(snap[h]["initial"]["A"]) for h in ("feedback","passive"))
for row,h in enumerate(("feedback","passive")):
    run=snap[h]
    states=[run["initial"],run["frames"][1],run["frames"][3],run["frames"][-1]]
    for j,(ax,f) in enumerate(zip(axs[row],states)):
        image=ax.imshow(np.array(f["A"]),origin="lower",extent=(0,8,0,8),vmin=0,vmax=vmax,cmap="viridis",interpolation="nearest")
        pos=np.array(f["positions"])
        ax.scatter(pos[:,0],pos[:,1],s=17,facecolor="white",edgecolor="#222222",linewidth=.45,alpha=.95)
        ax.set(xlim=(0,8),ylim=(0,8),aspect="equal",xticks=[0,4,8],yticks=[0,4,8])
        if row==0:ax.set_title(f"t = {f.get('time',0):g}")
        if j==0:ax.set_ylabel(h.capitalize()+"\\ny")
        if row==1:ax.set_xlabel("x")
fig.colorbar(image,ax=axs,label="Substrate A",shrink=.75)
fig.suptitle("Mobile catalysts and substrate field | matched initial conditions",fontsize=14)
plt.show()"""),
c("""fig,axs=plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
for c,ax in zip((c1,c2),axs):
    for label,col in [("feedback","#087e83"),("passive","#bb6b37"),("no-reaction","#909090")]:
        rr=[x for x in s["runs"] if x["cycle"]==c["id"] and x["phase"]=="heldout" and x["hypothesis"]==label]
        y=np.array([[0]+x["conversion_trace"] for x in rr])
        t=np.arange(y.shape[1])*.5
        ax.plot(t,y.mean(axis=0),label=label,color=col,lw=2)
        ax.fill_between(t,y.min(axis=0),y.max(axis=0),color=col,alpha=.14)
    ax.set(xlabel="Time (reduced units)",ylabel="Product fraction",title=c["id"]+" · "+str(c["design"]["design"]["invented_regime"]),ylim=(0,1))
    ax.legend(frameon=False)
plt.show()"""),
m("""## 4. Experiment — direct executable predictor callback
The engine searches across candidate interventions. Each request to the predictor **builds, compiles and executes** the corresponding model on three training seeds using the native ABI MD provider, caching only repeated requests. The search API returns the most discriminating regime or abstains. Predictions and the decision rule are committed before holding out three new seeds per arm.

Cycle 1 explores initial substrate contrast; Cycle 2 explores diffusion **because the first cycle's synthesis requests that follow-up**. The score considers uncertainty, so the largest raw difference does not necessarily win."""),
c("""fig,axs=plt.subplots(1,2,figsize=(9,3.8),layout="constrained")
for c,ax,axis in zip((c1,c2),axs,("contrast","diffusion")):
    for label,col in [("feedback","#087e83"),("passive","#bb6b37")]:
        rows=sorted([r for r in c["search"] if r["hypothesis"]==label],key=lambda z:z[axis])
        ax.errorbar([r[axis] for r in rows],[r["value"] for r in rows],yerr=[r["uncertainty"] for r in rows],fmt="o-",capsize=4,color=col,label=label)
    choice=c["design"]["design"]["invented_regime"][axis]
    ax.axvline(choice,color="#6951a5",linestyle=":",label="selected")
    ax.set(xlabel=axis.capitalize(),ylabel="Predicted conversion",title=f'{c["id"]}: score {c["design"]["design"]["score"]:.3f}')
    ax.legend(frameon=False,fontsize=8)
plt.show()
for c in (c1,c2):
    print(c["id"],"committed predictions:",[(p["label"],p["expected"]) for p in c["design"]["registered_predictions"]])"""),
m("""## 5. Evaluate — against held-out simulated observations
The held-out oracle is the feedback model evaluated at withheld seeds via the pre-existing viva-lammps plugin. These are useful for verifying the computational pipeline and intervention logic, not independent physical observations. Prediction intervals are heuristics based on only three training seeds. The negative control disables the reaction; all such runs yield zero product.

The actual evaluation API receives provisional evidence; no verdict is promoted to a discovery."""),
c("""fig,axs=plt.subplots(1,2,figsize=(9.2,3.6),layout="constrained",sharey=True)
for c,ax in zip((c1,c2),axs):
    for j,p in enumerate(c["design"]["registered_predictions"]):
        band=p["expected"];label=p["label"];color=["#087e83","#bb6b37"][j]
        ax.barh(j,band["high"]-band["low"],left=band["low"],height=.36,color=color,alpha=.5)
        ax.scatter(c["evaluation"]["heldout_arms"][label],np.full(3,j),s=25,color=color,edgecolor="white",zorder=3)
    ax.axvline(c["evaluation"]["synthetic_mean"],color="#6951a5",lw=2,ls="--",label="synthetic oracle mean")
    ax.set(yticks=[0,1],yticklabels=["Feedback","Passive"],xlabel="Final conversion",title=c["id"],xlim=(.55,.80))
    ax.legend(frameon=False,fontsize=7,loc="lower right")
plt.show()
for c in (c1,c2):
    e=c["evaluation"]
    print(c["id"],e["verdicts"],"advantage",f"{100*e['feedback_minus_passive']:.2f} percentage points")
    print("Actual Parquet read-back:",e["emitter_readback"])"""),
m("""## 6. Synthesize → Question
The explanation is created and checked by the existing ScientificExplanation API. Its evidence fingerprint determines the follow-up question and links versioned models in the next study. The policy is explicit, deterministic and authored; this is an implementation of bounded computational closure, not autonomous generation of scientific ideas.

The software has performed two linked cycles. In cycle 2, the supported feedback mechanism remains provisional, and a new refinement question is retained rather than declaring discovery complete."""),
c("""for c in (c1,c2):
    syn=c["synthesis"]
    print(c["id"],syn["explanation"]["claim"])
    print("  evidence:",syn["evidence_fingerprint"])
    print("  open liabilities:",syn["validation_issues"])
    print("  next question:",syn["next_question"])
assert c2["question"]["source"]==c1["synthesis"]["evidence_fingerprint"]
print("Follow-up versions link to:",[v["parent_ids"] for v in c2["versions"].values()])"""),
m("""## Verification and performance
All runs audit catalyst count, A+B, nonnegativity, field snapshot semantics and matching clocks. The same MD scenario executes through both the existing plugin and the C ABI module with exact agreement for all compared outputs. The warmed equal-readout comparison does **not** demonstrate a native speedup for this small workload: both paths already call native LAMMPS, Python is still the scheduler, and field calculations dominate.

The coupling interval was halved at fixed final time as a sensitivity diagnostic, not a formal stochastic convergence proof."""),
c("""b=load("benchmark.json")
print("Equal-readout warm median, 8 macro barriers:")
for backend,metrics in b["median"].items():print(backend,metrics)
print("Step refinement:",s["coupling_convergence"])
print("Maximum errors:",s["parity"])
print("Maximum A+B mass error:",s["max_mass_error"])
print((E/"audit-tests.log").read_text().splitlines()[-1])"""),
m("""## Executable replay
The evidence above comes from the recorded 52 executions. This cell independently recompiles and executes a smaller spatial model through the native ABI. To rerun the entire two-cycle investigation from scratch, use the final optional cell or the command in the README after building the native module and installing pinned dependencies."""),
c("""from model import run,Parameters
replay=run(Parameters(contrast=.9),blocks=4,backend="abi")
print("Fresh realization:",replay["realization_id"])
print("Final time / conversion:",replay["frames"][-1]["time"],replay["frames"][-1]["conversion"])
assert replay["frames"][-1]["mass_error"]<1e-6"""),
c("""# Optional complete rerun. New evidence directory avoids reusing run IDs.
# Set REPLAY_FULL=True after installing dependencies and building native/libcatalyst.so.
REPLAY_FULL=False
if REPLAY_FULL:
    import os,subprocess,sys,datetime
    env={**os.environ,"SPATIAL_EVIDENCE":"evidence/replay-"+datetime.datetime.now().strftime("%Y%m%d%H%M%S")}
    subprocess.run([sys.executable,"investigate.py"],env=env,check=True)
else:
    print("Recorded two-cycle evidence loaded; set REPLAY_FULL=True to regenerate it.")"""),
m("""## Next engineering steps
1. Upstream the overwrite-array audit fix; consolidate the checked-core PRs.
2. Make the v1 native module bindings and contracts generic, including previous-snapshot feedback at the native scheduler level. Move the reusable LAMMPS adapter into viva-lammps rather than maintain an alternate package.
3. Separate reaction and transport into independently declared processes with explicit split/reducer policy; integrate supported RoadRunner/COPASI SDKs and compare with existing Python-hosted providers.
4. Extend to varying cell types, dynamic geometry, multi-rate protocols and calibration against independent empirical data. Add dependency locking, cross-platform CI and realistic performance benchmarks.

**The milestone:** a scientific question is converted into checked executable models, the experiment selector actually calls those models, evidence drives an evaluated claim, and the claim generates the next question and executable study.""")
]
nb=new_notebook(cells=cells,metadata={"kernelspec":{"name":"python3","display_name":"Python 3","language":"python"}})
n.write(nb,"06_Spatial_Reactive_Catalyst_Discovery.ipynb")
