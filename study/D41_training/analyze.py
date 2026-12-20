"""D41 aggregation. Runs solely on the anonymous cluster counts with NumPy."""
import csv
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import numpy as np

ARMS=('frozen','centered','random')
MODES=('center','last','both')
HERE=Path(__file__).resolve().parent

def write(path,rows):
    with path.open('w',newline='',encoding='utf8') as f:
        wr=csv.DictWriter(f,list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def study(prefix):
    with (HERE/f'{prefix}_counts.csv').open() as f:
        rows=list(csv.DictReader(f))
    seeds=list(dict.fromkeys(int(row['seed']) for row in rows))
    users=list(range(1,10))
    assert len(seeds)==10
    idx={(r['train'],r['mode'],int(r['seed']),int(r['cluster'])):r for r in rows}
    assert len(rows)==len(idx)==810
    metrics=list(rows[0])[4:]
    # Axes: training arm, mode, paired checkpoint, participant.
    data={k:np.array([[[[int(idx[a,m,s,i][k]) for i in users] for s in seeds]
                     for m in MODES] for a in ARMS]) for k in metrics}
    for k in ['all_n','stable_n']+[f'class_{i}' for i in range(6)]:
        assert (data[k]==data[k][0,0,0]).all()
    assert np.array_equal(sum(data[f'class_{i}'] for i in range(6)),data['stable_n'])
    assert np.array_equal(sum(data[f'hit_{i}'] for i in range(6)),data['correct'])
    assert np.array_equal(sum(data[f'pred_{i}'] for i in range(6)),data['all_n'])
    assert np.array_equal(data['correct']-data['correct'][:,0:1],data['gained']-data['lost'])
    assert np.array_equal(data['stable_changes'],data['lost']+data['gained']+data['stable_switch_wrong'])
    assert (data['changes'][:,0]==0).all()
    # Cluster-resample by multiplying participant totals by their multiplicity in each draw.
    samples=np.random.default_rng(411207).integers(0,9,size=(20000,9))
    weights=np.eye(9,dtype=int)[samples].sum(1).T
    assert np.all(weights.sum(0)==9)
    def aggregate(op):
        values={k:op(v) for k,v in data.items()}
        assert (values['stable_n']>0).all()
        metrics_pct=dict(change=values['changes']/values['all_n'],
                         stable_change=values['stable_changes']/values['stable_n'],
                         accuracy=values['correct']/values['stable_n'],
                         accuracy_diff_vs_reset=(values['gained']-values['lost'])/values['stable_n'])
        return {k:v*100 for k,v in metrics_pct.items()}
    individual=aggregate(lambda v:v.sum(-1))
    pooled=aggregate(lambda v:v.sum((-2,-1)))
    draws=aggregate(lambda v:v.sum(-2)@weights)
    models,overview,contrasts,within=[],[],[],[]
    for i,a in enumerate(ARMS):
        for j,m in enumerate(MODES):
            for ix,s in enumerate(seeds+[0]):
                totals={k:int((v[i,j,ix] if s else v[i,j]).sum()) for k,v in data.items()}
                recall=[100*totals[f'hit_{c}']/totals[f'class_{c}'] for c in range(6) if totals[f'class_{c}']]
                pred=[totals[f'pred_{c}'] for c in range(6)]
                values={k:(individual[k][i,j,ix] if s else pooled[k][i,j]) for k in pooled}
                entry=dict(train=a,mode=m,seed=(s or 'pooled'),
                           **{k:totals[k] for k in metrics[:8]},**values,
                           balanced_acc=np.mean(recall),class_count=len(recall),
                           predicted_class_count=sum(c>0 for c in pred),
                           largest_class_pct=100*max(pred)/sum(pred))
                if s:
                    models.append(entry)
                else:
                    overview.append(entry)
            for k in pooled:
                if m=='center' and k!='accuracy':
                    continue
                lo,hi=np.percentile(draws[k][i,j],[2.5,97.5])
                vals=individual[k][i,j]
                within.append(dict(train=a,mode=m,metric=k,value=pooled[k][i,j],ci_low=lo,ci_high=hi,
                                   seed_min=vals.min(),seed_median=np.median(vals),seed_max=vals.max()))
    for i,h in [(2,1),(1,0),(2,0)]:
        for j,m in enumerate(MODES):
            for k in pooled:
                if m=='center' and k!='accuracy':
                    continue
                delta=draws[k][i,j]-draws[k][h,j]
                lo,hi=np.percentile(delta,[2.5,97.5])
                vals=individual[k][i,j]-individual[k][h,j]
                contrasts.append(dict(train=ARMS[i],minus=ARMS[h],mode=m,metric=k,
                                      diff_pp=pooled[k][i,j]-pooled[k][h,j],ci_low=lo,ci_high=hi,
                                      seed_min=vals.min(),seed_median=np.median(vals),seed_max=vals.max(),
                                      n_lower=int((vals<0).sum()),n_tied=int((vals==0).sum()),
                                      n_higher=int((vals>0).sum())))
    for k,rows in [('summary',overview),('seeds',models),('within',within),('contrast',contrasts)]:
        write(HERE/f'{prefix}_{k}.csv',rows)
    print(prefix)
    for r in contrasts:
        if r['minus']=='centered':
            print(r['mode'],r['metric'],*[round(r[z],4) for z in
                  ('diff_pp','ci_low','ci_high','seed_min','seed_median','seed_max','n_lower','n_higher')])
    print('Fewest predicted classes',min(r['predicted_class_count'] for r in models))

if __name__=='__main__':
    for dataset in ['fixed','detected']:
        if (HERE/f'{dataset}_counts.csv').exists():
            study(dataset)
