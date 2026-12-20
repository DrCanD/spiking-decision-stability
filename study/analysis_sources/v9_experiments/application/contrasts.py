"""Exploratory pre-specified-mode pairwise contrasts, evaluated after the primary test."""
from pathlib import Path
import os,csv
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
import numpy as np
H=Path(__file__).resolve().parent
d=np.load(H/'stream.npz')
m=[np.load(p) for p in sorted((H/'runs').glob('stream_*.npz'))]
assert len(m)==10
t=lambda v:np.tile(v,len(m))
names=list(m[0]['names']);p=np.concatenate([a['pred'] for a in m],axis=1);person=t(d['user'])
u=np.unique(person);n=len(u)
samples=np.random.default_rng(13419).multinomial(n,np.ones(n)/n,size=20000)
y=t(d['label']);main=t(d['lane']==0)
rows=[]
for use,scope in [((y>=0)&main,'stable'),((y>=0),'overlap_stable')]:
    count=np.array([(use&(person==s)).sum() for s in u]);den=samples@count
    for fr,to in [('both','last'),('both','first'),('both','periodic4'),('both','previous'),('network','filters')]:
        before=p[names.index(fr)];after=p[names.index(to)]
        delta=(after==y).astype(int)-(before==y)
        by=np.array([delta[use&(person==s)].sum() for s in u])
        lo,hi=np.percentile(100*(samples@by)/den,[2.5,97.5])
        a=((after!=before)&use).sum()
        rows.append(dict(scope=scope,source=fr,target=to,n=int(use.sum()),changed=a,changed_pct=100*a/use.sum(),gain=(delta[use]>0).sum(),loss=(delta[use]<0).sum(),increase_people=(by>0).sum(),decrease_people=(by<0).sum(),delta_pp=100*delta[use].mean(),ci_low=lo,ci_high=hi))
with (H/'contrasts.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(rows[0])

