"""Recompute article statistics and plot inputs from records.json.gz."""
import gzip
import csv, json, itertools
from pathlib import Path
from collections import Counter
import numpy as np
from scipy import stats

OUT = Path(__file__).resolve().parent

records=json.loads(gzip.decompress((OUT/'records.json.gz').read_bytes()))
W=A=Path('.')
seeds = [2000 + 41 * i for i in range(1,31)]
methods = ['MOHEFT','HOPS','ACT4JS','SPN-CWS','GATES','PD-EAC']
names = ['CyberShake_100','WfC_Varloc_271','AutonomousDriving_80','DynamicStream_4WFs']
ctrls = ['Equal weights (A2)','Random supplement','No elite imitation']
full = 'Full SA-DRL (A0)'

def group(p):
    runs=[records[(p/f'seed_{s}.json').as_posix()] for s in seeds]
    assert [r['seed'] for r in runs]==seeds
    return runs
def write(name, rows):
    with (OUT/name).open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def holm(p):
    # Keep the prespecified family size even when a comparison is untestable.
    v = np.array([1.0 if x is None else x for x in p])
    ix = np.argsort(v)
    adj = np.minimum(1, np.maximum.accumulate(v[ix] * np.arange(len(v), 0, -1)))[np.argsort(ix)]
    return [float(x) if y is not None else None for x, y in zip(adj,p)]

def ranks(v):
    n,k = v.shape
    r = stats.rankdata(v, axis=1).mean(axis=0)
    chi = stats.friedmanchisquare(*v.T).statistic
    F = (n-1)*chi/(n*(k-1)-chi)
    adj = holm(2*stats.norm.sf(np.abs(r[:-1]-r[-1])/np.sqrt(k*(k+1)/(6*n))))
    print('ranks', r.round(6), 'chi2, F, p', round(chi,6), round(F,6), stats.f.sf(F,k-1,(n-1)*(k-1)), 'Holm', [f'{p:.6g}' for p in adj])
    return r, adj

def check(run, rec, name):
    assert rec['evals']==(30 if name=='MOHEFT' else 240)
    j = .5*rec['cost']/run['C_heft']+.5*rec['energy_kj']/run['E_heft']+5*rec['cv']
    assert abs(j-rec['j_sla'])<1e-8
    if run['scen_id']!='DynamicStream_4WFs':
        assert abs(rec['cv']-max(0,rec['makespan']/run['deadline']-1))<1e-8


runs={w:group(W/'main_benchmarks'/w) for w in sorted({k.split('/')[1] for k in records if k.startswith('main_benchmarks/')})}
sids = [k for k in runs if '_ad' not in k]
assert len(runs)==28 and len(sids)==24
for sid, b in runs.items():
    for run in b:
        assert set(run['algorithms'])==set(methods)
        for alg in methods:
            check(run, run['algorithms'][alg], alg)
def vector(sid,key,ms=methods):
    return np.asarray([[r['algorithms'][a][key] for a in ms] for r in runs[sid]],float)
def M(key):
    return np.vstack([vector(s,key).mean(axis=0) for s in sids])

print('Main order', methods)
wins = []
for key in ('j_sla','cost','energy_kj'):
    z=M(key)
    wins.append(z[:,-1]==z.min(axis=1))
    diff=100*(1-z[:,-1]/z[:,-2])
    print(key,'wins',wins[-1].sum(),'all, Pegasus, WfCommons, tiered, staggered',diff.mean(), *[np.mean([x for x,s in zip(diff,sids) if s.startswith(tags)]) for tags in [('Montage','CyberShake','Sipht','Epigenomics','Inspiral'),('WfC_',),('Autonomous','Smart','Video'),('Dynamic',)]])
    ranks(z)
print('Joint wins', np.logical_and.reduce(wins).sum())
print('Met; deterministic beam row repeated',np.rint(M('feasible').sum(0)*30), 'overall time',M('wall_sec').mean(0))
for lo,hi in [(24,30),(31,79),(80,120),(121,331)]:
    ii=[i for i,s in enumerate(sids) if lo<=runs[s][0]['n_tasks']<=hi]
    print('time bin',lo,hi,len(ii),M('wall_sec')[ii].mean(0).round(5))
for sid in names[1::2]:
    print('Cost quartiles GATES then full',sid,np.percentile(vector(sid,'cost')[:,4:],[25,50,75],axis=0).round(4))
for sid in runs:
    if '_ad' in sid or sid in names[::2]:
        j = vector(sid,'j_sla').mean(axis=0)
        print('deadline',sid,methods[j.argmin()],j.round(5))
test = group(W/'general_pretrain')
targets=list(test[0]['unseen_test_results'])
assert len(targets)==14
single = ['HEFT']+methods[1:]
def test_values(s,k,ms=single):
    return np.array([[r['unseen_test_results'][s]['algorithms'][a][k] for a in ms] for r in test],float)
for i,rec in enumerate(test):
    assert rec['pretrain_episodes']==320
    for s,t in rec['unseen_test_results'].items():
        h=t['algorithms']['HEFT']
        for a,q in t['algorithms'].items():
            assert q['evals']==(30 if a=='MOHEFT' else 1)
            score=q['cost']/h['cost']/2+q['energy_kj']/h['energy_kj']/2+5*max(0,q['makespan']/t['deadline']-1)
            assert abs(score-q['j_sla'])<1e-8
zz=np.stack([test_values(s,'j_sla').mean(0) for s in targets])
print('Frozen',single,'wins',np.bincount(zz.argmin(axis=1),minlength=6),'below HEFT',sum(zz[:,-1]<1))
ranks(zz)
for sel in (targets,[s for s in targets if test[0]['unseen_test_results'][s]['n_tasks']>=1000]):
    print(len(sel),'held-out met',sum(test_values(s,'feasible').sum(0) for s in sel),
          'wall time incl beam last',np.mean([test_values(s,'infer_ms',single+['MOHEFT']) for s in sel],axis=(0,1)))
for s in names[::2]:
    b=group(W/'robustness'/s)
    print('Robustness at 0.15',s)
    for a in b[0]['sigmas']['0.15']:
        yy=np.mean([[r['sigmas']['0.15'][a][k] for k in ['mc_sla_rate','mc_cost_mean','mc_j_sla_mean']] for r in b],axis=0)
        print(a,yy.round(5))
# Paired diagnostics with unchanged raw Wilcoxon convention and fixed family sizes
abl={s:group(W/'ablation_8configs'/s) for s in names}
for s,rr in abl.items():
    for i,r in enumerate(rr):
        assert len(r['configs'])==8
        for k,rec in r['configs'].items():check(runs[s][i],rec,k)
        assert abs(r['configs'][full]['j_sla']-runs[s][i]['algorithms']['PD-EAC']['j_sla'])<1.e-12
        for k in ctrls+[full]:assert r['configs'][k]['feasible']
table=[]
boot=np.random.default_rng(42)
for c in ctrls:
    for s in names:
        def vals(cf,k):
            return np.array([d['configs'][cf][k] for d in abl[s]],float)
        x,y=vals(c,'j_sla'),vals(full,'j_sla')
        delta=x-y
        assert np.array_equal(np.abs(delta)<1e-12,delta==0)
        d0=delta[delta!=0]
        p=float(stats.wilcoxon(delta,alternative='two-sided',zero_method='wilcox').pvalue) if len(d0) else None
        ix=boot.integers(0,30,size=(40000,30))
        low,high=np.quantile(100*(1-y[ix].mean(1)/x[ix].mean(1)),[.025,.975])
        table.append(dict(scenario=s,control=c,control_mean=x.mean(),full_mean=y.mean(),
                          reduction_pct=100*(1-y.mean()/x.mean()),ci_low_pct=low,ci_high_pct=high,
                          W=int((delta>0).sum()),T=int((delta==0).sum()),L=int((delta<0).sum()),
                          median_control_minus_full=float(np.median(delta)),raw_p=p,
                          holm_family=4 if c==ctrls[0] else 8,adjusted_p=None,
                          control_cost=vals(c,'cost').mean(),full_cost=vals(full,'cost').mean(),
                          control_energy=vals(c,'energy_kj').mean(),full_energy=vals(full,'energy_kj').mean()))
        if len(d0)==5:
            # All 32 sign patterns of the five non-zero pairs.
            w=stats.rankdata(abs(d0))
            scores=abs(np.array(list(itertools.product([-1,1],repeat=5)))@w)
            print('Random-supplement sensitivity, exact two-sided signed-rank p',
                  float(np.mean(scores>=abs(np.sign(d0)@w))))
for family in [table[:4],table[4:]]:
    for row,adj in zip(family,holm([t['raw_p'] for t in family])):
        row['adjusted_p']=adj
write('paired_results.csv',table)
counts=[]
for s in names:
    c=Counter()
    for i,r in enumerate(group(A/'batch4_a0_telemetry'/s)):
        o=r['result']
        assert abs(o['j_sla']-abl[s][i]['configs'][full]['j_sla'])<=1e-12
        t=o['telemetry']
        c.update(t['consolidation'])
        c.update({k:t['elite'][k] for k in ('eligible_slots','triggered_updates','total_updates')})
        c['final_any_local']+=int(t['final_best_source_tag'].startswith('local_'))
    counts.append(dict(scenario=s,**dict(c)))
total=Counter()
for rec in counts:total.update({k:v for k,v in rec.items() if k!='scenario'})
counts.append(dict(scenario='ALL',**dict(total)))
write('reassignment_counts.csv',counts)
print('A0 counts',dict(total))
print('Rates per moved call', {k:round(100*total[k]/total['calls_with_moves'],3) for k in
    ('slot_differs_gt_1us','feasible_and_J_improved','late_after_rebuild','moved_entered_pop','supp_calls_visited','supp_calls_moved')})

# Cross-check three large-instance sensitivity comparisons.
with (OUT/'snapshot_sensitivity.csv').open(encoding='utf-8-sig') as file:
    diag=list(csv.DictReader(file))
assert len({(r['scenario'],r['seed']) for r in diag})==90
print('GATES CPU 64 / per-task deadlines and changed pairs',
      sum(int(r['cpu64_met']) for r in diag),sum(int(r['cpu_full_met']) for r in diag),
      sum(int(r['changed_placements'])>0 for r in diag))
F=OUT.parent/'figures'
ab=names
sa=methods[-1]
buf='PD-EAC (Risk-Buffered)'
meth=methods
held=targets
dl=['CyberShake_100_ad110','CyberShake_100','CyberShake_100_ad150','AutoDriving_80_ad110','AutonomousDriving_80','AutoDriving_80_ad150']
rob={w:group(W/'robustness'/w) for w in [ab[0],ab[2]]}
main=[dict(scenario=w,tasks=runs[w][0]['n_tasks']) for w in records['primary']]
def wt(p,s):p.write_text(s,encoding='utf8')
def av(v):return float(np.mean(v))
def avg(v):return dict(mean=av(v))
def arr(w,a,k):return np.array([s['algorithms'][a][k] for s in runs[w]])
def far(w,a,k):return np.array([s['unseen_test_results'][w]['algorithms'][a][k] for s in test])
def rar(w,u,a,k):return np.array([s['sigmas'][u][a][k] for s in rob[w]])
def figs():
    cws=['Montage_100','CyberShake_100','Montage_250','WfC_Varloc_271','VideoAnalytics_100','DynamicStream_4WFs']
    mm={w:dict(algorithms={'MOHEFT':{k:avg(arr(w,'MOHEFT',k)) for k in ['j_sla','cost']}},
               meta={'mean_history':{a:arr(w,a,'history').mean(axis=0).tolist() for a in meth[1:]} if w in ab[:3] else {}}) for w in dict.fromkeys(cws+ab[:3])}
    co=[dict(workflow=w,algorithm='SA-DRL' if a==sa else a,cost_USD=c) for w in cws for a in meth[1:] for c in arr(w,a,'cost')]
    zz={w:dict(algorithms={a:{k:avg(far(w,a,k)) for k in ['j_sla','infer_ms']} for a in single+['MOHEFT']}) for w in held}
    rr={w:{u:{a:{k:avg(rar(w,u,a,raw)) for k,raw in [('mc_sla_rate','mc_sla_rate'),('mc_j_sla','mc_j_sla_mean')]} for a in meth+[buf]} for u in g[0]['sigmas']} for w,g in rob.items()}
    bb={ab[2]+'_ad'+key:{a:dict(cost=avg(arr(w,a,'cost'))) for a in meth} for w,key in zip(dl[3:],['110','125','150'])}
    dr={'exp6_general_offline_pretrain':dict(train_summary={sa:{k:np.mean([t['train_logs'][sa][raw] for t in test],axis=0).tolist() for k,raw in [('mean_curve_sla_pct','curve_batch_sla_pct'),('mean_curve_lambda','curve_lambda')]}})}
    times={}
    for low,high in [(24,30),(31,79),(80,120),(121,331)]:
        ws=[r['scenario'] for r in main if low<=int(r['tasks'])<=high]
        times[f'{low}–{high}']={'n':len(ws),**{a:av([arr(w,a,'wall_sec') for w in ws]) for a in meth}}
    wt(F/'figure_data.json',json.dumps(dict(D=dr,Z=zz,M=mm,R=rr,B=bb,COST=co,TIME=times),ensure_ascii=False,indent=1))

figs()
print("Rebuilt paired comparisons, search counts and data for the experimental figures.")
