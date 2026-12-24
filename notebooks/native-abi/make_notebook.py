from pathlib import Path
import nbformat as nb
m=nb.v4.new_markdown_cell
c=nb.v4.new_code_cell
n=nb.v4.new_notebook(cells=[
m("""# Native process-bigraphs: reactive molecular dynamics

**Model building → native module composition → scientific experiment.**

Production LAMMPS integrates particles and applies stochastic forward/reverse topology transformations. The process-bigraph describes the model and observable coupling. The C++ host loads two native shared libraries and runs without Python callbacks. This is a synthetic coarse-grained demonstration in reduced Lennard-Jones units, not calibrated chemistry. Follow README.md to install and compile the host before running."""),
c("""from pathlib import Path
import os, sys, json, yaml, importlib.metadata as md
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
ROOT = next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'reactive_md'/'model.py').exists())
os.chdir(ROOT); sys.path.insert(0,str(ROOT))
from reactive_md.model import Parameters,read_spec,build_model,run_model
from reactive_md.native_execution import run_native,lower_native,NATIVE
from reactive_md.investigation import investigate
from benchmark import benchmark
for package in ('bigraph-schema','process-bigraph','viva-compiler','lammps','viva-discovery-engine','viva-emitters'):
    print(package,md.version(package))
assert (NATIVE/'viva-host').is_file(), 'Run bash native/build.sh first'
"""),
m("""## 1. Model-building algebra

Use existing CompositeSpec YAML for the model definition, not a new DSL. Tensor composition adds stores, a ledger Step and two open places. Site filling supplies molecular motion and reaction capabilities. A contextual rewrite fuses compatible capabilities into a typed resident LAMMPS handler. The **model-level** rewrite is distinct from molecular topology changes during simulation. The compiler checks the exact port face and update semantics before execution."""),
c("""spec=read_spec()
print(spec.name); print(yaml.safe_dump(spec.parameters,sort_keys=False))
p=Parameters(side=6,block=100,seed=137)
core,source,built=build_model(p)
print('Source place children:',list(source['world']))
print('Realized place children:',list(built.realization.document['world']))
print('Trace:'); print(json.dumps(built.receipt.trace,indent=1))
print('Audit findings:',built.receipt.findings)
core.allow_import('reactive_md')
doc=spec.to_document({'side':6},core=core,emit=False)
assert doc['state']==built.realization.document
print('CompositeSpec generator produces the same checked native document.')
"""),
m("""## 2. Native execution plan

Integer native ticks; 100 MD steps per barrier. The LAMMPS module owns solver state, neighbor lists and reaction topology. Its typed absolute observations feed an independently loadable conservation ledger. The compiler obtains five wires from the audited process-bigraph, not a handwritten scheduler. No particle-state copy is required for unobserved ports."""),
c("""out=ROOT/'evidence'/'notebook'
core,source,built,compiled=lower_native(p,out/'prepare',30)
print(compiled.to_text().replace(str(ROOT)+'/',''))
print('Wires:',len(compiled.wires))
print('Realization:',built.realization.id)
"""),
m("""## 3. Simulate actual reactive particles

LAMMPS bond/react applies two explicit molecule templates: unbound A/B and a bonded AB pair, with bound-state atom types. Contact binding and stretch-dependent unbinding are probabilistic. A reaction-disabled control has no binding. The ledger checks total atoms, monovalent capacity and B = C − D (current bonds equal cumulative creation minus destruction). A thermostat and topology events exchange energy; energy is not conserved here."""),
c("""native=run_native(p,out/'reactive-native',30)
py=run_model(p,30)
native_df=pd.DataFrame(native['rows']); py_df=pd.DataFrame(py['rows'])
for key in ('atoms','bonds','formed','broken','ticks','temperature','energy','bound_fraction'):
    np.testing.assert_allclose(native_df[key],py_df[key],rtol=0,atol=1e-9)
print('Final native row:',native['rows'][-1])
print('Native and Python scalar traces match.')
print('Python contract predicates checked:',py['contract_checks'])
print('Native scheduled barriers:',len(native['rows']))
print('Execution receipt:',native['plan']['status'],native['plan']['execution_id'][:26]+'…')
fig,axs=plt.subplots(1,2,figsize=(12,4.2),layout='constrained')
axs[0].plot(native_df.time,native_df.bound_fraction,lw=2,label='Native ABI')
axs[0].plot(py_df.time,py_df.bound_fraction,'--',lw=1.3,label='Python Composite')
axs[0].set(xlabel='Time (reduced LJ units)',ylabel='Fraction bound',ylim=(0,1),title='Same model, two execution targets');axs[0].legend()
axs[1].plot(native_df.time,native_df.formed,label='Association events',color='#236c8c')
axs[1].plot(native_df.time,native_df.broken,label='Dissociation events',color='#a8543e')
axs[1].plot(native_df.time,native_df.bonds,label='Bonds now',color='#313131')
axs[1].set(xlabel='Time (reduced LJ units)',ylabel='Count',title='Repeated topology changes');axs[1].legend()
plt.show()
"""),
c("""xyz=py['positions'][-1]; bonds=py['topology'][-1]; species=py['species']
fig=plt.figure(figsize=(8,6));ax=fig.add_subplot(projection='3d')
for t,color in [(1,'#2d6aa0'),(2,'#d57b39')]:
    q=xyz[species==t];ax.scatter(*q.T,s=20,c=color,alpha=.85,label='A' if t==1 else 'B')
for _,a,b in bonds:
    x,y=xyz[a-1],xyz[b-1]
    if np.max(abs(x-y))<p.length/2:ax.plot(*np.stack([x,y]).T,c='#4a4a4a',lw=.85,alpha=.7)
ax.set(xlim=(0,p.length),ylim=(0,p.length),zlim=(0,p.length),xlabel='x',ylabel='y',zlabel='z',title=f'Final topology: {p.n} particles, {len(bonds)} A–B bonds')
ax.legend();ax.set_box_aspect([1,1,1]);plt.show()
"""),
m("""## 4. Performance

The numerical solver is identical. The direct Python LAMMPS baseline already batches native calls. The native host performs an observer and scalar CSV emission. The Python Composite path publishes full positions every barrier; scalar-only native execution does not. Each number is one run of 1,000 native steps, excluding setup, on this CPU. This does not establish a production or equal-array-output speedup. It demonstrates a bounded cross-language interface and resident numerical state."""),
c("""bench=pd.DataFrame(benchmark(out/'bench'))
cols=['atoms','block','barriers','native_seconds','direct_python_lammps_seconds','python_composite_seconds','native_vs_python_composite','max_native_pbg_error']
display(bench[cols].round(5))
fig,ax=plt.subplots(figsize=(9,4))
x=np.arange(len(bench));w=.25
for i,(key,label) in enumerate([('native_seconds','Native ABI'),('direct_python_lammps_seconds','Direct Python → LAMMPS'),('python_composite_seconds','Python Composite')]):
    ax.bar(x+(i-1)*w,bench[key],w,label=label)
ax.set_xticks(x,[f"{a} atoms / {b}" for a,b in zip(bench.atoms,bench.block)]);ax.set_xlabel('Atoms / macro block (MD steps)');ax.set_ylabel('Seconds / 1,000 MD steps');ax.legend();ax.set_title('Measured execution time');plt.tight_layout();plt.show()
"""),
m("""## 5. Discovery Engine Model and Experiment operations

Actual ModelBuildRequest, model_version, capability routing, ExperimentSearchSpace and design_by_invention APIs. Forward simulations of reversible and irreversible hypotheses select an intervention from three temperatures (18 training runs). The registered bands and interpretation precede nine held-out runs. A synthetic reversible oracle is used only to validate the logic. The ParquetEmitter and RunReader provide an actual Viva evidence round-trip."""),
c("""r=investigate(out/'discovery')
model_op=json.loads((out/'discovery'/'model-operation.json').read_text())
exp_op=json.loads((out/'discovery'/'experiment-operation.json').read_text())
print('Model request:',model_op['request'])
print('Model versions:',{k:v['id'] for k,v in model_op['model_versions'].items()})
print('Selected intervention:',r['regime'],'score:',exp_op['design']['score'])
print('Rule precommitted:',exp_op['decision_criterion']['precommitted'])
print('Held-out means:',r['arms'])
print('Synthetic verdict:',r['verdict'])
print('Emitter evidence:',json.loads((out/'discovery'/'emitter-evidence.json').read_text()))
"""),
c("""fig,ax=plt.subplots(figsize=(9,4.5))
colors={'reversible':'#236c8c','irreversible':'#a8543e','disabled':'#999999'}
for m in colors:
    arms=[z for z in r['heldout'] if z['mechanism']==m]
    t=np.array([row['time'] for row in arms[0]['rows']])
    traces=np.array([[row['bound_fraction'] for row in z['rows']] for z in arms])
    ax.plot(t,traces.mean(0),label=m,color=colors[m],lw=2)
    ax.fill_between(t,traces.min(0),traces.max(0),color=colors[m],alpha=.13)
ax.set(xlabel='Reduced time',ylabel='Fraction of particles bound',ylim=(-.02,1.02),title='Held-out runs: 3 seeds per arm at selected temperature');ax.legend();plt.show()
"""),
m("""## 6. Stable Viva interface

- bigraph-schema: typed, semantic composition contracts and rewrites.
- process-bigraph: versioned C ABI, clock, scheduler, wires.
- viva-compiler: elaboration, provider binding and native lowering.
- viva-lammps / other simulator packages: native engine providers, model plugins. Existing viva-lammps has a LammpsModel plugin seam; source reviewed but not installed/modified here. Move the native provider there rather than duplicating model-specific Processes.
- viva-emitters: evidence persistence and readback.
- Discovery Engine: model requests, experimental designs, predictions and evidence. Workbench/API: run plan dispatch and reporting.

Current limitations: static common-barrier graphs, one writer, absolute stores, contiguous CPU i64/f64 only. No multi-rate runtime, dynamic graph rewrites, checkpoint/restart, device buffers, general reducers, or production compatibility certification yet. This is an ABI preview, not a finalized stable release. Full Discovery Engine autonomy and real chemical validation are not claimed.""")
])
n.metadata.kernelspec={'display_name':'Python 3','language':'python','name':'python3'}
nb.write(n,Path(__file__).with_name("04_Reactive_MD_Native_ABI.ipynb"))
