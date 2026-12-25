from nbformat.v4 import new_notebook,new_markdown_cell as m,new_code_cell as c
import nbformat
nb=new_notebook(cells=[
m("""# Native closed-loop discovery
### Reusable compiled process bigraphs · 151 scientific runs · two linked discovery cycles

**Vivarium | Compositional systems biology | Discovery Engine**

Can the same checked spatial model be compiled once, instantiated over many interventions, executed entirely by the native host, and used by the Discovery Engine to choose informative experiments and generate a subsequent question?

This notebook reports actual execution, following [notebook 07](https://github.com/vivarium-collective/viva-compiler/tree/pbml/native-spatial-scaling). The model is synthetic, with two moving catalyst populations and three chemical species. Reference measurements below are held-out seed simulations, not empirical observations.

Changes in existing repositories: [process-bigraph #313](https://github.com/vivarium-collective/process-bigraph/pull/313), [viva-compiler #7](https://github.com/vivarium-collective/viva-compiler/pull/7), [discovery-engine #371](https://github.com/vivarium-collective/discovery-engine/pull/371). Reuses [viva-lammps #16](https://github.com/vivarium-collective/viva-lammps/pull/16) and [Spatio-Flux #98](https://github.com/vivarium-collective/spatio-flux/pull/98). All are draft changes, not main releases."""),
c("""from pathlib import Path
import json,gzip,numpy as np
import matplotlib.pyplot as plt
P=Path('published-discovery')
load=lambda name:json.loads((P/name).read_text())
with gzip.open(P/'runs.json.gz','rt') as f:runs=json.load(f)
with gzip.open(P/'canonical-plans.json.gz','rt') as f:plans=json.load(f)
s=load('investigation.json');bench=load('benchmark.json');videos=load('video-metadata.json')
plt.rcParams.update({'figure.dpi':78,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
print('Engine environment:',s['engine'])
print('Scientific runs:',s['actual_runs'],'unique records:',s['unique_record_ids'],'unique execution IDs:',s['unique_execution_ids'])
print('Templates:',len(s['templates']),'total investigation elapsed:',round(s['total_seconds'],2),'s')
print('Max relative mass error:',s['max_relative_mass_error'])
print('Batch counts:',s['run_count_by_batch'])"""),
m(r"""## 1. One checked model, many native runs

Checked tensor, typed fill and contextual rewrite rules elaborate the four independent mechanisms into a Process Bigraph. The compiled static template fixes graph, port shapes, ABI and clock. At generation $k$:

- MD Process: $P^{k+1}=M(P^k,u^k)$, resident LAMMPS.
- Reaction Process: $R^{k+1}=\mathcal R(F^k,O^k)$, occupancy-dependent exact first-order $A\rightarrow B\rightarrow C$.
- Diffusion Step: $F^{k+1}=D(R^{k+1})$, explicit periodic diffusion.
- Sensing Step: $(O^{k+1},u^{k+1})=S(P^{k+1},F^{k+1})$, occupancy and field-derived guidance.

Both catalyst gains are independently configurable. Processes receive previous-generation values before advancing; Steps receive current values in dependency order. Actual initial fields, occupancy and control are hashed, exact typed binary files. Per-run provider configs and assets are bound and hashed separately. A shape/clock change needs another template, a seed/rate/gain/diffusion change does not.

No Python callbacks in the native execution loop. Safe borrowing avoids redundant host freezing when the producer cannot receive a prior-phase bind; potentially mutating Process feedback still freezes. Consumer copies remain."""),
c("""r=load('selected-receipt-0.json')
for k in ['realization_id','template_id','plan_id','execution_id']:print(k,r[k])
for w in r['wires']:print(w['epoch'].ljust(8),w['source']+'.'+w['output'],'→',w['target']+'.'+w['input'])
print('Initial asset hashes:',[(i['source']+'.'+i['port'],i['sha256'][:16]) for i in r['initials']])
print('Host transfers:',r['transfer_metrics'])
print('Full final-array hashes:',{k:v['sha256'][:16] for k,v in r['snapshots'].items()})"""),
m("""## 2. Performance and semantic preservation

Matched inline, binary-frozen and binary-borrow-safe versions use identical seeds, clocks, model and numerical providers at 4,096 / 16,384 / 65,536 particles. Every scalar trajectory row and all five final arrays matched exactly. Separate build, run binding and native loop timing. One matched trial at each scale; not a universal speedup claim."""),
c("""print(f'{"Particles":>10} {"Inline compile":>14} {"Template compile":>17} {"Bind run":>10} {"Compile ratio":>15} {"Frozen MB saved":>17}')
for x in bench:
    print(f"{x['particles']:10,d} {x['legacy_compile_s']:14.4f} {x['template_compile_s']:17.4f} {x['bind_s']:10.4f} {x['legacy_compile_s']/x['template_compile_s']:15.1f} {x['frozen_metrics']['host_frozen_bytes']/1e6:17.2f}")
print('All final array errors:',[x['max_array_error'] for x in bench])
fig,ax=plt.subplots(1,2,figsize=(8.8,3.6),layout='constrained')
n=[r['particles'] for r in bench]
for key,col,lab in [('legacy_compile_s','#b75332','Inline compile'),('template_compile_s','#087c85','Template compile'),('bind_s','#8056a6','Per-run asset binding')]:
    ax[0].plot(n,[r[key] for r in bench],'-o',color=col,label=lab)
ax[0].set(xscale='log',yscale='log',xlabel='Particles',ylabel='Seconds',title='Build time');ax[0].legend(fontsize=8)
for key,col,lab in [('legacy_realization_bytes','#b75332','Inline realization'),('template_realization_bytes','#087c85','Structural realization'),('legacy_plan_bytes','#e6a15a','Inline plan'),('optimized_plan_bytes','#8056a6','Binary-bound plan')]:
    ax[1].plot(n,[r[key] for r in bench],'-o',color=col,label=lab)
ax[1].set(xscale='log',yscale='log',xlabel='Particles',ylabel='Bytes',title='Symbolic payload size');ax[1].legend(fontsize=8)
plt.show()
print('Native loop seconds (inline / borrow-safe / binary frozen):')
for x in bench:print(x['particles'],round(x['legacy_native_s'],3),round(x['optimized_native_s'],3),round(x['freeze_binary_native_s'],3))
print('Investigation host frozen bytes:',s['native_host_frozen_bytes'],'previous borrowed bytes:',s['previous_borrowed_bytes'])
print([l for l in (P/'tests.log').read_text().splitlines() if 'passed' in l][-1])"""),
m("""## 3. Cycle 1: substrate guidance and transport

**Question → Hypothesize → Model.** When does substrate-directed motion cause greater catalyst–substrate colocalization than passive thermal redistribution? Dual guidance versus passive motion are the authored competing models. The actual ModelBuildRequest and acquisition routes select resident LAMMPS and Spatio-Flux mechanisms. One template for 4,096 particles, one for the 16,384-particle transfer.

The primary observable is concentration sampled by the catalyst population divided by the field mean; 1 indicates uniform association. Product fraction C is secondary.

**Experiment.** The actual design-by-invention scorer searches diffusion. The current composed experiment planner normalizes run specs, deduplicates shared effects, keeps seed replicates distinct, checks controls, reserves budget, and sends reserved specs to the native adapter. Predictions and held-out simulated reference measurements have distinct roles. Six unseen seeds test bands committed before held-out execution. The authored deterministic policy provides the candidate scientific question, models and intervention domain; the engine actually selects the regime."""),
c("""colors={'dual_guidance':'#087c85','passive':'#d15b37','first_only':'#8056a6','reaction_off':'#888888'}
def show_cycle(cyc):
    axis=cyc['axis'];measure=cyc['measure'];tab=cyc['prediction_table'];reg=cyc['preregistration']['regime'];e=cyc['evaluation'];registered=cyc['preregistration']['registered_predictions']
    print('Question:',cyc['question']['question'])
    print('Selected:',reg,' | verdicts:',e['verdicts'])
    print('Candidate requests → runs:',cyc['candidate_requests'],'→',cyc['candidate_runs'],'| held-out:',cyc['heldout_requests'],'→',cyc['heldout_runs'])
    fig,axs=plt.subplots(1,2,figsize=(8.8,3.6),layout='constrained')
    for name in colors:
        rr=sorted([p for p in tab if p['hypothesis']==name],key=lambda p:p[axis])
        if rr:axs[0].errorbar([p[axis] for p in rr],[p['mean'] for p in rr],yerr=[p['sd'] for p in rr],fmt='-o',capsize=3,label=name.replace('_',' '),color=colors[name])
    axs[0].axvline(reg[axis],ls='--',color='#a0a0a0');axs[0].set(xlabel=axis,ylabel=measure,title='Candidate native predictions');axs[0].legend(fontsize=8)
    for i,(name,ms) in enumerate(e['arm_statistics'].items()):
        v=ms[measure]['values'];axs[1].scatter([i]*len(v),v,color=colors[name],alpha=.65)
        axs[1].plot([i-.22,i+.22],[ms[measure]['mean']]*2,color=colors[name],lw=3)
        pr=next((x for x in registered if x['label']==name),None)
        if pr:
            lo,hi=pr['expected']['low'],pr['expected']['high'];axs[1].fill_between([i-.34,i+.34],lo,hi,color=colors[name],alpha=.13)
    axs[1].set(xticks=list(range(len(e['arm_statistics']))),xticklabels=[n.replace('_','\\n') for n in e['arm_statistics']],ylabel=measure,title='Held-out arm measurements')
    plt.show()
    for n,stat in e['arm_statistics'].items():print(n,{k:round(v['mean'],5) for k,v in stat.items()})
    print('Paired mean effect:',{k:round(v,6) for k,v in e['effect'].items()})
    print('Larger-domain transfer:',{n:{k:round(v['mean'],5) for k,v in st.items()} for n,st in e['scale_transfer'].items()})
    print('Emitter readback:',e['emitter_readback'])
    print('SYNTHESIZE →',cyc['synthesis']['next_question'])
    print('Trigger:',cyc['synthesis']['next_question_trigger'])
    print('Evidence fingerprint:',cyc['synthesis']['evidence_fingerprint'])
show_cycle(s['cycles'][0])"""),
m("""**Evaluate → Synthesize.** The independent-seed simulated reference falls within the dual-guidance band and outside the passive band. This is provisional model-internal discrimination, not confirmation of an actual biological mechanism. The paired perturbation reveals a downstream product effect too. The synthesis preserves unresolved alternatives and provides an evidence fingerprint as the causal input to cycle 2.

## 4. Cycle 2: contribution of downstream catalyst guidance

**Question → Hypothesize → Model.** The new question is selected conditionally on cycle 1's evidence. Competing explanations: dual guidance versus first-catalyst-only guidance, with the selected diffusion carried forward. Reuse the same structural template.

**Experiment → Evaluate → Synthesize.** Search second-stage kinetic rate, then commit prediction bands and run held-out interventions, including passive motion and a zero-reaction negative control. The larger-domain simulations stress robustness to domain size, not grid convergence."""),
c("""show_cycle(s['cycles'][1])
assert s['cycles'][1]['question']['source']==s['cycles'][0]['synthesis']['evidence_fingerprint']
print('Closure witness: cycle 2 question references cycle 1 evidence fingerprint.')
for c in s['cycles']:print(c['id'],'explanation validation:',c['synthesis']['validation_issues'])"""),
m("""## 5. Spatial evidence and top-simulation videos

Full final fields, particle positions/types, occupancy and controls are exact typed binary snapshots. These previews show fields block-averaged to 64×64 or smaller and sample 2,048 particles. Metrics are calculated from full arrays.

The three videos show the top primary-observable held-out dual-guidance simulation of each cycle, and the top-product 16,384-particle dual-guidance transfer. This is explicitly a best-case visualization, not the inferential sample. The movies contain generation zero and eight genuine replayed coupling barriers, with final arrays verified against the original run. See accompanying MP4s; use render_videos.py to reproduce."""),
c("""v=np.load(P/'spatial-previews.npz')
fig,ax=plt.subplots(3,4,figsize=(9.4,7.2),layout='constrained')
for i,info in enumerate(videos):
    f=v[f'fields{i}'];L=float(v[f'L{i}'])
    for j,(name,cmap) in enumerate(zip(['A · substrate','B · intermediate','C · product'],['Blues','Purples','Oranges'])):
        im=ax[i,j].imshow(f[j],origin='lower',cmap=cmap,extent=(0,L,0,L));fig.colorbar(im,ax=ax[i,j],shrink=.6)
        if i==0:ax[i,j].set_title(name)
    ax[i,3].imshow(f[2],origin='lower',cmap='Greys',extent=(0,L,0,L),alpha=.45)
    pos=v[f'positions{i}'];types=v[f'types{i}']
    for n,col in [(1,'#087c85'),(2,'#d15b37')]:
        pp=pos[types==n];ax[i,3].scatter(*pp.T,s=1.4,c=col,alpha=.7,linewidths=0)
    if i==0:ax[i,3].set_title('Particles & product')
    ax[i,0].set_ylabel(f"{info['cycle']}\\n{info['parameters']['side']**2:,} particles\\nseed {info['parameters']['seed']}")
    for aa in ax[i]:aa.set_xticks([]);aa.set_yticks([])
plt.show()
for info in videos:print(info['filename'],'|',info['frames'],'verified frames |',info['measure'],round(info['selected_value'],6),'|',info['record_id'][:20])"""),
m("""## 6. Inspect the investigation ledger

The native adapter executes the actual composed ExperimentPlan and checks its model/template identity. Distinct seed replicates remain distinct, candidate vs reference roles remain separate, and shared prediction requests deduplicate. The recorded artifact hashes, full scalar trajectories, model/config IDs and simulated authority travel with each run record. The published compressed ledger retains all 151 records; raw arrays are regenerated by replay."""),
c("""for name,pp in sorted(plans.items()):
    n=sum(len(x['replicates']) or 1 for x in pp['allocation']['reserved'])
    print(name,'specs',len(pp['specs']),'runs',n,'reserved cost',pp['allocation']['reserved_cost'],'stop',pp['stop'],'valid',pp['validation']['complete'])
ex=next(x for x in runs if x['record_id']==videos[0]['record_id'])
print('Example:',ex['record_id'],ex['spec_id'])
print('Authority:',ex['source_authority'],'plan/execution:',ex['plan_id'],ex['execution_id'])
print('Trajectory length:',len(ex['trajectory']),'last:',ex['trajectory'][-1])
for x in s['templates']:print('Template:',x)
print('Mean bind time:',s['mean_per_run_bind_s'],'mean execution elapsed:',s['mean_per_run_execute_s'])"""),
m("""## 7. Live replay: plan, execute, resume

Small executable replay: compile the same graph for 64 particles, submit two canonical effects with two seeds and duplicate prediction refs, then resume without rerunning verified results. Captured outputs come from execution. Full investigation source is investigation.py; benchmark is benchmark_optimized.py."""),
c("""from scale_model import Params,compile_libraries,compile_model
from investigation import make_req,run_batch,CANDIDATE
compile_libraries()
base=Params(side=8,grid=8,blocks=2,block=10,gain=0.,gain2=0.)
_,result,t,dt,_=compile_model(base,deferred=True)
req=[make_req(t,base,iv,seed,CANDIDATE,'conversion',ref)
     for iv in ({},{'gain':10.,'gain2':10.}) for seed in (901,902) for ref in ('pred-a','pred-b')]
rows,pl=run_batch('notebook-replay',t,base,req,budget=4,record=False)
again,_=run_batch('notebook-replay',t,base,req,budget=4,record=False)
assert len(rows)==len(again)==4 and all(r['reused'] for r in again)
print('Eight requests →',len(rows),'canonical native runs; resume reuses',sum(r['reused'] for r in again),'verified records.')"""),
m("""## 8. Engineering synthesis

- Structural reuse eliminates large symbolic-array work. Typed hashed initialization preserves required port faces.
- Host byte traffic fell, but the solver-bound native wall clock did not establish a general speedup. LAMMPS and consumer copies remain.
- Discovery closure is demonstrated by actual phase APIs, experiment selection, canonical budget planning, native execution, independent-seed evaluation and evidence-linked next question. Starting hypotheses and closure policy are authored; this is not autonomous LLM generation or the full workspace advance_cycle driver.
- Next: persistent native workers with reset/checkpoint semantics, provider-copy counters, workbench run-registry and transition-authority integration, multirate and dynamic topology, independent empirical observations, clean main-source CI.

See README_native_discovery.md for exact pins, environment and limitations.""")
],metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python','version':'3.12'}})
nbformat.write(nb,'08_Native_Closed_Discovery.ipynb')
