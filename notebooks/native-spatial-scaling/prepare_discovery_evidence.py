import json,gzip,shutil,hashlib,csv
from pathlib import Path
import numpy as np
from render_videos import select
E=Path("evidence/investigation");P=Path("published-discovery");P.mkdir(exist_ok=True)
s=json.loads((E/"summary.json").read_text())
runs=s.pop("runs")
for c in s["cycles"]:
    c.pop("record_dir",None)
    # Capture script v1 reused the request-list variable for scale-transfer
    # after held-out execution. Reconstruct the actual pre-dedup count from
    # its recorded preregistration and explicit request enumeration rule:
    # one shared control + each arm x each registered prediction per seed.
    pre=c["preregistration"]
    c["heldout_requests"]=len(pre["seeds"])*(1+len(pre["arms"])*len(pre["registered_predictions"]))
s["publication_correction"]="Corrected held-out request counts from recorded preregistration (the original summary reused the scale-transfer request variable). No runs, observations, decisions or receipt identities changed."
# Preserve canonical plan/run identities, numerical values, config and snapshot hashes.
for r in runs:
    path=Path(r.pop("artifact_dir"))
    r["trajectory"]=[{k:float(v) for k,v in row.items()} for row in csv.DictReader((path/"trajectory.csv").open())]
    r["artifact_relative"]=str(path.relative_to(E.resolve()))
s["source_pins"]={
 "bigraph-schema":"175dda94e5e40704c2b24f640d94a3dfb9ff399a",
 "process-bigraph":"22e3b9eb624b6808bc4d168ff5347207e29e8151",
 "viva-compiler":"6c037d64473aaed23217c3f578aa119a672ef8cf",
 "discovery-engine-adapter":"40a0a49c538aed1a1f19af2cc748459faafbdd2a",
 "discovery-engine-planner":"68ae227f0042f755dd851048321e70bca09b47b0",
 "viva-lammps":"5bbee07d06aaf36f47f8e9fe6a122981420f5656",
 "spatio-flux":"c77ef266ed4f5baf1775a05dae7eeedc231d581d"}
s["run_count_by_batch"]={b:sum(x["batch"]==b for x in runs) for b in sorted({x["batch"] for x in runs})}
s["mean_per_run_bind_s"]=float(np.mean([x["bind_seconds"] for x in runs]))
s["mean_per_run_execute_s"]=float(np.mean([x["execute_seconds"] for x in runs]))
s["native_host_frozen_bytes"]=sum(x["transfer_metrics"]["host_frozen_bytes"] for x in runs)
s["previous_borrowed_bytes"]=sum(x["transfer_metrics"]["host_previous_borrowed_bytes"] for x in runs)
(P/"investigation.json").write_text(json.dumps(s,indent=2))
with gzip.open(P/"runs.json.gz","wt") as f:json.dump(runs,f,separators=(",",":"))
plans={str(f.parent.relative_to(E)):json.loads(f.read_text()) for f in E.glob("cycle-*/*/planner.json")}
with gzip.open(P/"canonical-plans.json.gz","wt") as f:json.dump(plans,f,separators=(",",":"))
shutil.copyfile("evidence/benchmark/summary.json",P/"benchmark.json")
shutil.copyfile("../tests.log",P/"tests.log")
vid=[]
for j in range(3):
    f=Path("../videos")/f"video-metadata-{j}.json"
    if f.is_file():vid.extend(json.loads(f.read_text()))
(P/"video-metadata.json").write_text(json.dumps(vid,indent=2))
arr={}
for i,(cycle,scale) in enumerate([("cycle-1",False),("cycle-2",False),("cycle-2",True)]):
    r,p,m,name=select(cycle,scale)
    d=Path(r["artifact_dir"]);fields=np.fromfile(d/"snapshot-fields.bin",dtype="float64").reshape(3,p.grid,p.grid)
    pos=np.fromfile(d/"snapshot-positions.bin",dtype="float64").reshape(p.n,2);types=np.fromfile(d/"snapshot-types.bin",dtype="int64")
    idx=np.random.default_rng(9).choice(p.n,min(2048,p.n),replace=False)
    factor=max(1,p.grid//64);coarse=lambda x:x.reshape(3,p.grid//factor,factor,p.grid//factor,factor).mean(axis=(2,4)).astype("float32")
    arr[f"initial{i}"]=coarse(p.initial()["fields"]);arr[f"fields{i}"]=coarse(fields)
    arr[f"positions{i}"]=pos[idx].astype("float32");arr[f"types{i}"]=types[idx].astype("int8");arr[f"L{i}"]=p.L
    rec=json.loads((d/"plan-receipt.json").read_text())
    (P/f"selected-receipt-{i}.json").write_text(json.dumps(rec,indent=2))
np.savez_compressed(P/"spatial-previews.npz",**arr)
print("Published evidence", [(f.name,f.stat().st_size) for f in P.iterdir()])
