"""Stress more frequent exchange; keep total microscopic steps identical within each pair."""
from scale_model import *
import statistics
out=Path("evidence/stress");out.mkdir(parents=True,exist_ok=True)
rows=[]
for side,blocks,block,n in [(64,80,10,2),(128,80,10,2),(256,8,50,1)]:
    for j in range(n):
        r=compare(Params(side=side,grid=side,seed=301+j,blocks=blocks,block=block),out/f"{side}-{j}",order="native-first" if j==0 else "python-first")
        rows.append(r)
        (out/"runs.json").write_text(json.dumps(rows,indent=2))
        print(side,j,blocks,block,r["native_seconds"],r["python_seconds"],r["speedup"],r["max_array_error"],flush=True)
