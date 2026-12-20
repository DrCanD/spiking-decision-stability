"""Exploratory equal-budget ranking. No test inputs used for adjusting methods or thresholds."""
from pathlib import Path
import numpy as np,csv
R=Path(__file__).resolve().parent
def select(score,budget):
    order=np.argsort(score,kind='stable')
    mask=np.zeros(len(score),bool)
    mask[order[:budget]]=True
    return mask
def margin(scores):
    top=np.partition(scores,-2,axis=1)[:,-2:]
    return top[:,1]-top[:,0]
def result(seed):
    p=R/'main'/f'SSC_{seed}'
    a=np.load(R/f'SSC_{seed}.npz');b=np.load(p/'raw.npz')
    changed=b['direct'][1:]!=b['center']
    failed=(b['verdict'][0]<0)
    assert np.array_equal(b['direct'][0],b['center']) and not (b['verdict'][0]==0).any()
    budget=failed.sum()
    hits=changed.any(0)
    out={}
    for method,mask in [('center_prefix_family',failed),('center_top2',select(margin(a['rounded']),budget)),('mf_top2',select(margin(a['mf']),budget))]:
        out[method]=dict(n=len(mask),budget=int(budget),flip_cases=int(hits.sum()),flip_caught=int(hits[mask].sum()),
                      flip_events=int(changed.sum()),events_caught=int(changed[:,mask].sum()))
    return out
seeds=[42,123,999]
res={s:result(s) for s in seeds}
res['pooled']={m:{k:sum(res[s][m][k] for s in seeds) for k in d} for m,d in res[42].items()}
with (R/'risk_posthoc.csv').open('w',encoding='utf8',newline='') as f:
    w=csv.writer(f)
    w.writerow(['seed','method','n','flagged','cases','caught','events','events_caught','case_recall_pct','case_precision_pct','event_recall_pct'])
    for s,r in res.items():
        for m,d in r.items():
            w.writerow([s,m,*d.values(),100*d['flip_caught']/d['flip_cases'],100*d['flip_caught']/d['budget'],100*d['events_caught']/d['flip_events']])

