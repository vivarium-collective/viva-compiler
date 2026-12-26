from pathlib import Path
from nbformat.v4 import new_notebook, new_markdown_cell as m, new_code_cell as c
import nbformat
nb=new_notebook(cells=[
m("""# Native spatial scaling
## A compiled process bigraph with resident LAMMPS and spatial reaction–diffusion

**Vivarium | Native model execution | Engineering investigation**

Can a checked, bidirectionally coupled process bigraph execute entirely in a native scheduler while producing the same numerical state as Python Composite, and what performance benefit does removing Python scheduling actually deliver?

This is a synthetic two-catalyst periodic system -- a stress test of Model and Experiment, following the earlier two-cycle scientific discovery demonstration. It is not an empirically calibrated tissue or a fresh autonomous discovery run. The four provider roles are independent, reusable native ABI modules.

The experimental branches are in the actual existing repositories: [Process Bigraph #312](https://github.com/vivarium-collective/process-bigraph/pull/312), [Viva Compiler #5](https://github.com/vivarium-collective/viva-compiler/pull/5), [Viva LAMMPS #16](https://github.com/vivarium-collective/viva-lammps/pull/16), and [Spatio-Flux #98](https://github.com/vivarium-collective/spatio-flux/pull/98). These are draft changes, not releases."""),
c("""from pathlib import Path
import json, statistics, numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
E=Path('published-evidence')
load=lambda name:json.loads((E/name).read_text())
sweep=load('scale.json'); stress=load('stress.json')
plt.rcParams.update({'figure.dpi':105,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
print('Coarse schedule:',sweep['design'])
print('Paired trials:',len(sweep['runs'])+len(stress))"""),
m("""## 1. Model -- the algebra, not a handwritten runtime

A checked tensor assembles the world stores and sites; typed fill places abstract mechanisms in the sites; contextual rewrite rules elaborate each mechanism into a Process or Step with typed shared-store links. The compiler binds provider capabilities and lowers the resulting realization into a native plan.

Let $F^k$ be the three concentration arrays, $P^k$ the particle positions and types, $O^k$ the two voxel occupancy arrays, and $u^k$ the force controls. At a macrostep:

- **Process MD:** $P^{k+1}=M_\\Delta(P^k,u^k)$, using resident LAMMPS.
- **Process reaction:** $R^{k+1}=\\mathcal R_\\Delta(F^k,O^k)$, exact local first-order $A\\to B\\to C$ cascade.
- **Step diffusion:** $F^{k+1}=D_\\Delta(R^{k+1})$, periodic explicit finite differences with stable substeps.
- **Step sense:** $(O^{k+1},u^{k+1},q^{k+1})=S(P^{k+1},F^{k+1})$, deterministic occupancy, first-harmonic feedback, conversion and conservation ledger.

Previous-generation inputs are frozen **before any module binds inputs**. Then both Processes advance; then the current-generation Steps run in topological order. Explicit generation-zero store values close the feedback loop. This is a symmetric macro-barrier, not arbitrary multirate scheduling and not a claim of splitting convergence.

The following is the actual representative compiled receipt, with large initial arrays replaced by fingerprints for publication."""),
c("""receipt=load('representative-receipt.json')
print('Realization:',receipt['realization_id'])
print('Plan:',receipt['plan_id'])
print('Execution:',receipt['execution_id'],receipt['status'])
for mod in receipt['modules']:
    print(mod['role'].upper(),mod['id'])
for w in receipt['wires']:
    print(w['epoch'].ljust(8),w['source']+'.'+w['output'],'->',w['target']+'.'+w['input'])
print('Initials:',[(v['source'],v['port'],v['preview_shape']) for v in receipt['initials']])
print('Final snapshots:',[(k,v['bytes']) for k,v in receipt['snapshots'].items()])"""),
m("""## 2. Spatial dynamics

Two distinct catalyst populations move with coarse-grained soft repulsion, thermal forcing and concentration-derived feedback. Local catalyst occupancy drives the two reaction stages. Diffusion alters the fields, and the fields alter subsequent particle motion. The physical domain grows at fixed initial catalyst density when the model scales. This is **not refinement convergence**.

The largest completed paired run is visualized below. Concentration images are block averages of actual saved arrays to 64×64, and the scatter shows a deterministic sample of 2,048 particles. Analysis and equivalence checks use the full arrays, not these previews."""),
c("""a=np.load(E/'visualization.npz')
L=float(a['L']); extent=(0,L,0,L); names=['A: substrate','B: intermediate','C: product']
fig,axs=plt.subplots(2,3,figsize=(9.4,6.4),layout='constrained')
for j in range(3):
    vmax=max(a['initial'][j].max(),a['final'][j].max())
    for i,key in enumerate(['initial','final']):
        ax=axs[i,j];im=ax.imshow(a[key][j],origin='lower',extent=extent,vmin=0,vmax=vmax,cmap='viridis')
        ax.set_title(names[j]+' | '+('initial' if i==0 else 'final'))
        ax.set_xticks([]);ax.set_yticks([])
        fig.colorbar(im,ax=ax,shrink=.75)
plt.show()
fig,ax=plt.subplots(figsize=(5.5,4.7),layout='constrained')
ax.imshow(a['final'][2],origin='lower',extent=extent,cmap='Greys',alpha=.48)
for typ,col in [(1,'#087c85'),(2,'#d15b37')]:
    p=a['positions'][a['types']==typ]
    ax.scatter(*p.T,s=4,c=col,alpha=.7,label=f'Catalyst {typ}',linewidths=0)
ax.legend(loc='upper right',markerscale=2);ax.set_title('Final product field and sampled catalysts')
ax.set(xlabel='x (reduced units)',ylabel='y (reduced units)')
plt.show()"""),
m("""## 3. Experiment -- a controlled comparison

Use **the exact same compiled numerical providers** in both cases. On the reference path the actual Python Process Bigraph Composite calls the libraries through the ABI bridge. On the native path the C++ host drives them without Python callbacks. Both use the same realization, seeds, clocks, scalar observation at each barrier and final arrays. Warm-up excluded; three paired trials per coarse scale, alternating execution order. One CPU thread. The native timing is the measured host loop; Python timing includes its loop and final write, while elapsed-total metrics separately include plan/startup or Python materialization. Compilation is separate.

The experiment asks how much *orchestration* matters, rather than comparing different solver algorithms."""),
c("""print(f'{"Particles":>10} {"Fields":>10} {"Native (s)":>12} {"Python (s)":>12} {"Speedup":>10} {"Compile (s)":>12}')
for r in sweep['scales']:
    print(f"{r['particles']:10,d} {r['field_values']:10,d} {r['native_seconds']:12.3f} {r['python_seconds']:12.3f} {r['median_paired_speedup']:10.2f} {r['compile_seconds']:12.3f}")
fig,axs=plt.subplots(1,2,figsize=(9,3.5),layout='constrained')
x=[s['particles'] for s in sweep['scales']]
for k,col,lab in [('native_seconds','#087c85','Native host'),('python_seconds','#d15b37','Python Composite')]:
    axs[0].plot(x,[s[k] for s in sweep['scales']],'-o',color=col,label=lab)
    for s in sweep['runs']:axs[0].scatter(s['particles'],s[k],color=col,alpha=.22,s=16)
axs[0].set(xscale='log',yscale='log',xlabel='Catalyst particles',ylabel='Loop time (s)',title='Coarse coupling (800 MD ticks)');axs[0].legend()
axs[1].axhline(1,color='#777',ls='--',lw=1)
axs[1].plot(x,[s['median_paired_speedup'] for s in sweep['scales']],'-o',color='#087c85',label='16 exchange barriers')
for side in [64,128]:
    rr=[r for r in stress if r['parameters']['side']==side and r['parameters']['blocks']==80]
    if rr:
        axs[1].scatter(side**2,statistics.median(r['speedup'] for r in rr),marker='D',c='#d15b37',s=45,label='80 barriers' if side==64 else None)
axs[1].set(xscale='log',xlabel='Catalyst particles',ylabel='Python time / native time',title='Paired speedup');axs[1].legend()
plt.show()
print('Finer coupling and one larger stress trial:')
for r in stress:
    p=r['parameters']
    print(f"{r['particles']:>6,d} particles | {p['blocks']:>2} barriers x {p['block']:>2} ticks | native {r['native_seconds']:.3f}s | Python {r['python_seconds']:.3f}s | {r['speedup']:.2f}x | compile {r['compile_seconds']:.3f}s")
"""),
m("""## 4. Evaluate -- verify state, solver and conservation before claiming performance

Final state equivalence compares all five full arrays: concentration fields, positions, catalyst types, occupancy and control. Scalar trajectory tests verify synchronized clocks, particle counts, conversion and mass conservation.

Independent component checks compare existing Viva LAMMPS against native LAMMPS, the cascade against SciPy matrix exponential and actual Viva Tellurium/RoadRunner, and the spatial stencil against the released Spatio-Flux 1.5.5 **explicit** operator. The current Spatio-Flux main branch uses an implicit FiPy solver; that general solver is deliberately not replaced."""),
c("""rows=sweep['runs']+stress
print('Largest:',max(r['particles'] for r in rows),'particles;',max(r['field_values'] for r in rows),'field values')
print('Max absolute array errors:',{k:max(r['max_array_error'][k] for r in rows) for k in rows[0]['max_array_error']})
print('Max relative mass error:',max(r['relative_mass_error'] for r in rows))
print('Independent provider checks:',json.dumps(load('provider-checks.json'),indent=2))
print('Tests:',[l for l in (E/'tests.log').read_text().splitlines() if 'passed' in l][-1])
fig,ax=plt.subplots(figsize=(7.1,3.6),layout='constrained')
largest=max(rows,key=lambda r:r['particles'])
for r in [x for x in sweep['runs'] if x['particles']==16384]+[largest]:
    t=r['trajectory']
    ax.plot([v['ticks'] for v in t],[v['conversion'] for v in t],label=f"{r['particles']:,} particles seed {r['parameters']['seed']}")
ax.set(xlabel='MD ticks',ylabel='C / total chemical mass',title='Conversion trajectories (synthetic model)');ax.legend(fontsize=8)
plt.show()"""),
m("""## 5. Synthesize -- what the experiment identifies as the next bottleneck

- **Correctness:** the native host is a viable alternative execution target for this contract subset; no numerical sacrifice was required to remove Python orchestration.
- **Performance:** a resident solver already performs substantial work in native code even when driven by Python. For coarse coupling, scheduling gains shrink at larger sizes; finer exchange can benefit more. Current benchmark sizes, seed counts and CPU environment do not establish a universal speedup. Moreover, end-to-end startup and compilation matter.
- **Design:** prioritize compact typed arrays and external/binary initial-state assets instead of enormous JSON defaults, reusable compiled plans independent of experiment seeds, and copy accounting / buffer sharing. Measure resident solver versus orchestration wall time and bytes copied. Then generalize to many modules, multirate scheduling and native SBML with supported public SDKs.
- **Discovery closure:** the Model operation produces a content-addressed checked realization. Experiment executes a compiled plan and produces a receipt with provider, plan and output hashes. Evaluate can consume it as evidence. Next, connect this execution target to the previous flagship Discovery Engine's real experiment adapter and run a controlled policy selecting models, interventions and held-out tests. No simulated result here validates a biological claim.

### 6. Replay
The code below builds the package-hosted native providers and executes a new small checked graph with both schedulers. The captured outputs are from a real executed replay. On a machine without the compiler/packages, the earlier evidence cells still run independently. To repeat the full sweep, see README."""),
c("""from scale_model import Params, compile_libraries, compare
compile_libraries()
trial=compare(Params(side=8,grid=8,seed=707,blocks=3),Path('evidence/notebook-replay'))
print('Replay realization:',trial['realization_id'])
print('Native seconds:',trial['native_seconds'],'Python seconds:',trial['python_seconds'])
print('Final array errors:',trial['max_array_error'])
assert max(trial['max_array_error'].values()) == 0""")
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}})
nbformat.write(nb,Path('07_Native_Spatial_Scaling.ipynb'))
