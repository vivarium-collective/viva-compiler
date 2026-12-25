"""Replay prefix horizons, verify last snapshot exactly, render actual spatial frames.

No interpolated positions, no fabricated frames: each video frame is the
generation-zero state or a completed coupling barrier from native execution.
"""
from pathlib import Path
from dataclasses import replace
import json,sys,subprocess,time,csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scale_model import *
HERE=Path(__file__).resolve().parent;OUT=HERE/"evidence/investigation";VIDEOS=HERE.parent/"videos";VIDEOS.mkdir(exist_ok=True)
def select(cycle,scale=False):
    root=OUT/cycle
    pre=json.loads((root/"preregistration.json").read_text())
    name=pre["reference_arm"];arm=pre["arms"][name]
    rows=json.loads((root/("scale-transfer" if scale else "heldout")/"records.json").read_text())
    measure="conversion" if scale else pre["registered_predictions"][0]["observable"]
    ok=lambda r:all(r["intervention"].get(k,r["initial_state"].get(k))==v for k,v in arm.items())
    chosen=max([r for r in rows if ok(r)],key=lambda r:r["measurements"][measure])
    base=Params(**{**chosen["initial_state"],**chosen["intervention"],"seed":chosen["replicate"]["seed"]})
    return chosen,base,measure,name
def data_from(r):
    p=Path(r["artifact_dir"]);return {k:np.fromfile(p/f"snapshot-{k}.bin",dtype="int64" if k in ("types","occupancy") else "float64") for k in ("fields","positions","types","occupancy")}
def replay(row,p,folder,template):
    initial=p.initial()
    snaps=[{k:initial[k] for k in ("fields","positions","types","occupancy")}]
    trace=[0.]
    for b in range(1,p.blocks+1):
        prefix=replace(p,blocks=b)
        prior=folder/f"prefix-{b}"/"native"
        if (prior/"plan-receipt.json").is_file():
            rec=json.loads((prior/"plan-receipt.json").read_text())
            assert rec["status"]=="completed" and rec["template_id"]==template.id
            from hashlib import sha256
            for label,meta in rec["snapshots"].items():
                assert sha256((prior/f"snapshot-{label}.bin").read_bytes()).hexdigest()==meta["sha256"]
            assert sha256((prior/"trajectory.csv").read_bytes()).hexdigest()==rec["trajectory_sha256"]
            tr=[{k:float(v) for k,v in r.items()} for r in csv.DictReader((prior/"trajectory.csv").open())]
            states={k:np.fromfile(prior/f"snapshot-{k}.bin",dtype=snaps[0][k].dtype).reshape(snaps[0][k].shape) for k in snaps[0]}
        else:
            plan,_=bind_template(prefix,template,folder/f"prefix-{b}"/"assets",OUT/"initial-assets")
            tr,states,native,total=native_run(prefix,plan,prior)
        snaps.append({k:states[k] for k in snaps[0]});trace.append(tr[-1]["conversion"])
        if b==p.blocks:
            original=data_from(row)
            for key,value in snaps[-1].items():
                assert np.array_equal(value.ravel(),original[key]),f"replay differs from selected run: {key}"
    align=np.array([[(s["fields"][z]*s["occupancy"][z]).sum()/s["occupancy"][z].sum()/s["fields"][z].mean() for z in (0,1)] for s in snaps])
    return snaps,np.asarray(trace),align

def video(cycle,scale,filename):
    row,p,measure,name=select(cycle,scale)
    folder=HERE/"evidence/video-replay"/filename.replace(".mp4","");folder.mkdir(parents=True,exist_ok=True)
    _,result,t,_,_=compile_model(p,deferred=True)
    assert t.id==row["model"],(t.id,row["model"])
    states,conversion,align=replay(row,p,folder,t)
    # Fixed color scales and particle IDs for all frames.
    v=[max(float(s["fields"][j].max()) for s in states) for j in range(3)]
    idx=np.random.default_rng(39).choice(p.n,min(4096,p.n),replace=False)
    tvals=np.arange(len(states))*p.interval
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"axes.spines.top":False,"axes.spines.right":False,"axes.titleweight":"semibold"})
    for i,state in enumerate(states):
        fig=plt.figure(figsize=(16,9),dpi=110,facecolor="#ffffff")
        gs=GridSpec(2,4,figure=fig,height_ratios=[1,.64],left=.058,right=.975,bottom=.105,top=.865,wspace=.29,hspace=.35)
        fig.text(.045,.962,"VIVARIUM  /  NATIVE SPATIAL DISCOVERY",fontsize=12,fontweight="bold",color="#146e78")
        fig.text(.045,.925,("Cycle 1: substrate guidance" if cycle=="cycle-1" else "Cycle 2: downstream production")+("  |  larger-domain transfer" if scale else ""),fontsize=22,fontweight="bold",color="#1b2936")
        fig.text(.97,.962,f"Actual native state  •  {i:02d}/{p.blocks:02d} barriers",ha="right",fontsize=12,color="#45556a")
        fig.text(.97,.925,f"t = {tvals[i]:.2f}  |  {p.n:,} catalysts  |  {p.grid} × {p.grid} voxels",ha="right",fontsize=12,color="#45556a")
        for j,(title,cmap) in enumerate(zip(["A  ·  Substrate","B  ·  Intermediate","C  ·  Product"],["Blues","Purples","Oranges"])):
            ax=fig.add_subplot(gs[0,j]);im=ax.imshow(state["fields"][j],origin="lower",extent=(0,p.L,0,p.L),cmap=cmap,vmin=0,vmax=v[j],interpolation="nearest")
            ax.set_title(title,loc="left");ax.set_xticks([]);ax.set_yticks([]);fig.colorbar(im,ax=ax,fraction=.047,pad=.03)
        ax=fig.add_subplot(gs[0,3]);im=ax.imshow(state["fields"][2],origin="lower",extent=(0,p.L,0,p.L),cmap="Greys",alpha=.48,vmin=0,vmax=v[2])
        for k,color in [(1,"#078a96"),(2,"#d45b33")]:
            ids=idx[state["types"][idx]==k];ax.scatter(state["positions"][ids,0],state["positions"][ids,1],s=3.8,alpha=.75,c=color,linewidths=0,label=f"Catalyst {k}")
        ax.set_title("Particles over product field",loc="left");ax.set_xticks([]);ax.set_yticks([]);ax.legend(loc="upper right",fontsize=8,markerscale=1.8,framealpha=.93)
        if p.n>len(idx):ax.set_xlabel(f"Fixed sample of {len(idx):,} particles")
        ax=fig.add_subplot(gs[1,:2])
        ax.plot(tvals,conversion,color="#cfdbdd",lw=2);ax.plot(tvals[:i+1],conversion[:i+1],"-o",color="#ba511d",lw=2.8,ms=4)
        ax.axvline(tvals[i],color="#707d88",ls=":",lw=1);ax.set_xlim(0,tvals[-1]);ax.set_ylim(0,max(conversion)*1.15+1e-6)
        ax.set_title(f"Product fraction  ·  {100*conversion[i]:.2f}%",loc="left");ax.set(xlabel="Reduced time",ylabel="C / total chemical mass");ax.grid(alpha=.16)
        ax=fig.add_subplot(gs[1,2:]);ax.axhline(1,color="#a8b2b6",ls="--",lw=1,label="Uniform association")
        for j,col in [(0,"#078a96"),(1,"#d45b33")]:
            ax.plot(tvals,align[:,j],color=col,lw=1,alpha=.18);ax.plot(tvals[:i+1],align[:i+1,j],"-o",color=col,lw=2.4,ms=4,label=f"Catalyst {j+1} & {'A' if j==0 else 'B'}")
        ax.set(xlim=(0,tvals[-1]),ylim=(max(0,min(align.min(),1)*.8),max(align.max(),1)*1.18),xlabel="Reduced time",ylabel="Weighted concentration / field mean")
        ax.set_title("Catalyst–substrate colocalization",loc="left");ax.legend(loc="best",fontsize=9);ax.grid(alpha=.16)
        fig.text(.045,.022,f"Selected visualization: {name.replace('_',' ')}  ·  seed {p.seed}  ·  D = {p.diffusion:g}  ·  k₂ = {p.rate2:g}  ·  gains = {p.gains}  |  Synthetic model, not empirical data",fontsize=10,color="#45556a")
        fig.savefig(folder/f"frame-{i:02d}.png",facecolor="white");plt.close(fig)
    # True barrier frames held for 0.8s each. No temporal interpolation.
    out=VIDEOS/filename
    subprocess.run(["ffmpeg","-v","error","-y","-framerate","5/4","-i",str(folder/"frame-%02d.png"),"-c:v","libx264","-preset","medium","-crf","20","-pix_fmt","yuv420p","-r","25","-movflags","+faststart",str(out)],check=True)
    meta={"filename":filename,"cycle":cycle,"scale_transfer":scale,"record_id":row["record_id"],"execution_id":row["execution_id"],"measure":measure,"selected_value":row["measurements"][measure],"parameters":asdict(p),"frames":len(states),"final_replay_matches_full_original":True,"duration_s":len(states)*.8}
    (folder/"metadata.json").write_text(json.dumps(meta,indent=2))
    print("VIDEO",meta,flush=True)
    return meta
def main():
    jobs=[("cycle-1",False,"01_Guided_Catalysts.mp4"),("cycle-2",False,"02_Reaction_Cascade.mp4"),("cycle-2",True,"03_Large_Spatial_Investigation.mp4")]
    idx=int(sys.argv[1]) if len(sys.argv)>1 else None
    result=[video(*j) for i,j in enumerate(jobs) if idx is None or i==idx]
    (VIDEOS/("video-metadata-"+str(idx)+".json")).write_text(json.dumps(result,indent=2))
if __name__=="__main__":main()
