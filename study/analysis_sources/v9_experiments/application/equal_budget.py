"""Post-hoc analysis requested after inspection of the primary results.
Each alternative resets 32 counters in a two-layer, 32-neuron-per-layer network.
Use identical participants, fixed model seeds, windows and 20,000 bootstrap replicates.
"""
from pathlib import Path
import os,csv
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
H=Path(__file__).resolve().parent;d=np.load(H/'stream.npz')
m=[np.load(p) for p in sorted((H/'runs').glob('stream_*.npz'))]
assert len(m)==10
names=list(m[0]['names'])
subject=d['user'];primary=d['lane']==0;y=d['label']
p=np.stack([a['pred'] for a in m],1)
c=p[names.index('center')]
a=p[names.index('first')] # carry first, reset last
b=p[names.index('last')]  # reset first, carry last
u=np.unique(subject);n=len(u)
boot=np.random.default_rng(13419).multinomial(n,np.ones(n)/n,size=20000)
rows=[]
for scope,mask in [('stable',primary&(y>=0)),('all',primary),('overlap_stable',y>=0)]:
    codes=np.array([mask&(subject==s) for s in u],dtype=int)
    def per(val):return codes@np.broadcast_to(val,c.shape).sum(0)
    total=per(True);known=per(y>=0)
    src=per(a!=c);dst=per(b!=c)
    ac=per(a==y);bc=per(b==y)
    def bounds(num,den):
        return np.percentile(100*(boot@num)/(boot@den),[2.5,97.5])
    lo,hi=bounds(src-dst,src)
    L,U=bounds(bc-ac,known)
    for tag,idx in [('pooled',np.ones(len(u),bool))]+[(str(s),u==s) for s in u]:
        f=lambda v:v[idx].sum()
        rows.append(dict(status='post_hoc_after_primary_results',scope=scope,group=tag,n=f(total),scored=f(known),
                         reset_last_changes=f(src),reset_first_changes=f(dst),reset_last_correct=f(ac),reset_first_correct=f(bc),
                         reset_last_accuracy=100*f(ac)/f(known),reset_first_accuracy=100*f(bc)/f(known),
                         gain_pp=100*f(bc-ac)/f(known),gain_low=L if tag=='pooled' else None,gain_high=U if tag=='pooled' else None,
                         better_accuracy=f(bc>ac),fewer_changes=f(dst<src),reduction_pct=100*f(src-dst)/f(src),
                         reduction_low=lo if tag=='pooled' else None,reduction_high=hi if tag=='pooled' else None))
with (H/'equal_budget_posthoc.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(rows[0])

