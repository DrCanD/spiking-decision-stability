"""Recompute tables from aggregate counts. No weights or sensor data required."""
from pathlib import Path
import csv
import os
import sys
for v in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[v]='1'
import numpy as np
base=Path(__file__).resolve().parent
source=Path(sys.argv[sys.argv.index('--folder')+1]) if '--folder' in sys.argv else base
draw=np.random.default_rng(4803).integers(0,9,(20000,9))
seeds={42,123,999,2027,31415,17,73,211,1013,4093}
def load(path):
    with (source/path).open() as f:
        rows=list(csv.DictReader(f))
    return {k:np.asarray([r[k] for r in rows],float if k.endswith('abs') or k=='probability_mass' else int)
            for k in rows[0]}
def record(name,rows):
    with_name=source/(name+'.csv')
    if '--write' in sys.argv:
        with with_name.open('w',newline='') as f:
            c=csv.DictWriter(f,fieldnames=list(rows[0]))
            c.writeheader()
            c.writerows(rows)
    expected=with_name if with_name.exists() else base/(name+'.csv')
    with expected.open() as f:
        reference=list(csv.DictReader(f))
    assert len(reference)==len(rows)
    for observed,ref in zip(rows,reference):
        for k,v in observed.items():
            if isinstance(v,(float,np.floating)):
                assert abs(v-float(ref[k]))<=1.e-8
            else:
                assert str(v)==ref[k],(name,k,v,ref[k])

def verify(view,c,d):
    tuples=set(zip(c['participant'],c['session'],c['seed'],c['neuron']))
    assert len(c['seed'])==len(tuples)==6080
    assert set(c['participant'])==set(range(1,10)) and set(c['seed'])==seeds
    assert set(c['neuron'])==set(range(1,33))
    assert len(set(zip(c['participant'],c['session'])))==19
    assert len(d['participant'])==len(set(zip(d['participant'],d['seed'])))==90
    assert set(d['seed'])==seeds and set(d['participant'])==set(range(1,10))
    for i,s in enumerate(d['seed']):
        g=(c['seed']==s)&(c['participant']==d['participant'][i])
        assert np.sum(g)==32*d['initial'][i]
        assert c['windows'][g].sum()==32*d['windows'][i]
    for policy in ('reset','carry'):
        count=c[policy+'_total']
        err=c[policy+'_abs']
        assert np.all((0<=count)&(count<=16*c['windows']))
        assert np.max(abs(abs(count-c['probability_mass'])-err))<1.e-9
        assert np.array_equal(err>.5,c[policy+'_over'])
    assert np.array_equal(np.floor(.5+c['probability_mass']),c['carry_total'])
    assert (c['carry_abs']<=.5).all() and (c['carry_abs']<=c['reset_abs']).all()
    assert np.array_equal(c['reset_total']!=c['carry_total'],c['reset_abs']>.5)
    assert np.all(c['reset_abs']<=.5*c['windows'])
    for policy in ('first','last','both'):
        assert np.array_equal(d[policy+'_correct']-d['reset_correct'],d[policy+'_gains']-d[policy+'_losses'])
        assert (d[policy+'_stable_changes']<=d[policy+'_changes']).all()
        assert (d[policy+'_gains']+d[policy+'_losses']<=d[policy+'_stable_changes']).all()
    expected={'fixed':(25310,14400,12630,3615,12060,800,12603,3661,12056),
              'detected':(5920,3590,2947,952,2754,204,2925,959,2744)}
    fields=('windows','stable','reset_correct','first_changes','first_correct',
            'last_changes','last_correct','both_changes','both_correct')
    assert tuple(d[k].sum() for k in fields)==expected[view]

def interval(v,person,scale=1.):
    n=np.bincount(person,minlength=10)[1:]
    sums=np.bincount(person,weights=v,minlength=10)[1:]
    denom=n[draw].sum(1)
    assert denom.min()>0
    return np.percentile(scale*sums[draw].sum(1)/denom,[2.5,97.5])

def main():
    summary,ci,decisions=[],[],[]
    for view in ('fixed','detected'):
        c,d=(load(view+'_'+key+'.csv') for key in ('counts','decisions'))
        verify(view,c,d)
        for subset in ('all','either_active'):
            active=(c['reset_total']>0)|(c['carry_total']>0)
            valid=np.full(len(active),True) if subset=='all' else active
            for u in range(10):
                mask=valid if u==0 else valid&(c['participant']==u)
                for policy in ('reset','carry'):
                    err=c[policy+'_abs'][mask]
                    n=c[policy+'_total'][mask]
                    assert len(err)
                    summary.append(dict(view=view,subset=subset,participant=u or 'all',policy=policy,
                        n=len(n),silent=np.sum(n==0),mean_abs=err.mean(),median_abs=np.median(err),
                        max_abs=err.max(),above_half=np.sum(err>.5),above_half_pct=100*np.mean(err>.5)))
            for metric,values,scale in (
                ('reset_mean',c['reset_abs'],1.),('carry_mean',c['carry_abs'],1.),
                ('reset_over_half_pct',c['reset_over'],100.),('carry_over_half_pct',c['carry_over'],100.),
                ('mean_reset_minus_carry',c['reset_abs']-c['carry_abs'],1.)):
                lo,hi=interval(values[valid],c['participant'][valid],scale)
                ci.append(dict(view=view,subset=subset,metric=metric,n=valid.sum(),
                        estimate=scale*values[valid].mean(),lower95=lo,upper95=hi))
        for policy in ('reset','first','last','both'):
            correct=d[policy+'_correct'].sum()
            changes=d[policy+'_changes'].sum() if policy!='reset' else 0
            decisions.append(dict(view=view,policy=policy,n=d['windows'].sum(),stable_n=d['stable'].sum(),
                changes=changes,change_pct=100*changes/d['windows'].sum(),correct=correct,
                accuracy_pct=100*correct/d['stable'].sum()))
    record('summary',summary)
    record('cluster',ci)
    record('classification',decisions)
    print('Verified 12,160 session-network-neuron rows, 180 model-participant totals and 20 interval rows.')
if __name__=='__main__':
    main()
