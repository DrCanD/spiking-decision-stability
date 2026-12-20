"""Control analyses for frozen HAPT predictions. No fitting or output-dependent cut points."""
from pathlib import Path
import os,csv,io,zipfile
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
H=Path(__file__).resolve().parent;d=np.load(H/'stream.npz')
m=[np.load(p) for p in sorted((H/'runs').glob('stream_*.npz'))]
assert len(m)==10
names=list(m[0]['names'])
age=d['history'];subject=d['user'];exp=d['exp'];start=d['start'];primary=d['lane']==0
trans=d['has_transition'];unlab=d['unlabelled'];y=d['label']
p=np.stack([a['pred'] for a in m],1)
c=p[names.index('center')];a=p[names.index('both')];b=p[names.index('last')]
u=np.unique(subject);n=len(u)
assert np.all((a[:,age==0]==b[:,age==0])&(a[:,age==0]==c[:,age==0]))
boot=np.random.default_rng(13419).multinomial(n,np.ones(n)/n,size=20000)
def table(name,rows):
    with (H/(name+'.csv')).open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def frac(num,den):
    return 100.*num/den if den else None
def bounds(num,den):
    vals=boot@den;mask=vals>0
    if not mask.any():return None,None
    return np.percentile(100*(boot@num)[mask]/vals[mask],[2.5,97.5])
def row(name,mask,label):
    codes=np.array([mask&(subject==s) for s in u])
    def per(val):return codes.astype(int)@np.broadcast_to(val,c.shape).sum(0)
    total=per(True)
    known=per(label>=0)
    src=per(a!=c);dst=per(b!=c)
    ac=per(a==label);bc=per(b==label)
    low,hi=bounds(src-dst,src)
    clo,chi=bounds(src-dst,total)
    lo,up=bounds(bc-ac,known)
    src_lo,src_hi=bounds(src,total);dst_lo,dst_hi=bounds(dst,total)
    signs=dict(people_better_accuracy=(bc>ac).sum() if known.sum() else None,
               people_worse_accuracy=(bc<ac).sum() if known.sum() else None,
               people_fewer_changes=(dst<src).sum(),people_more_changes=(dst>src).sum())
    return dict(group=name,windows=mask.sum(),n=total.sum(),n_scored=known.sum(),both_diff=src.sum(),last_diff=dst.sum(),
                both_diff_pct=frac(src.sum(),total.sum()),last_diff_pct=frac(dst.sum(),total.sum()),
                both_low=src_lo,both_high=src_hi,last_low=dst_lo,last_high=dst_hi,
                reduction_pct=frac(src.sum()-dst.sum(),src.sum()),reduction_low=low,reduction_high=hi,
                reduction_pp=frac(src.sum()-dst.sum(),total.sum()),reduction_pp_low=clo,reduction_pp_high=chi,
                both_correct=ac.sum() if known.sum() else None,last_correct=bc.sum() if known.sum() else None,
                both_accuracy=frac(ac.sum(),known.sum()),last_accuracy=frac(bc.sum(),known.sum()),
                accuracy_delta_pp=frac(bc.sum()-ac.sum(),known.sum()),accuracy_low=lo,accuracy_high=up,**signs)
groups=dict(stable=primary&(y>=0),all=primary,all_after_first=primary&(age>0),stable_after_first=primary&(age>0)&(y>=0),
            mixed=primary&(y<0),mixed_after_first=primary&(y<0)&(age>0),with_transition=primary&trans,
            mixed_without_transition=primary&(y<0)&~trans,includes_unlabelled=primary&unlab,
            overlap_stable=(y>=0),overlap_all=np.ones(len(y),bool))
assert np.array_equal(groups['mixed'],groups['with_transition']|groups['mixed_without_transition'])
assert not np.any(groups['with_transition']&groups['mixed_without_transition'])
out=[row(k,v,y) for k,v in groups.items()]
table('usage',out)
print('scope,N,both pct,last pct,reduction,low,high,accuracy delta,persons better accuracy,persons fewer changes')
for val in out:
    print(*[val[k] if not isinstance(val[k],float) else round(val[k],4) for k in ('group','n','both_diff_pct','last_diff_pct','reduction_pct','reduction_low','reduction_high','accuracy_delta_pp','people_better_accuracy','people_fewer_changes')])
rows=[]
for label,mask in groups.items():
    for subj in u:
        use=mask&(subject==subj);scored=use&(y>=0)
        src=(a[:,use]!=c[:,use]).sum();dst=(b[:,use]!=c[:,use]).sum()
        ac=(a[:,scored]==y[scored]).sum();bc=(b[:,scored]==y[scored]).sum()
        rows.append(dict(group=label,subject=subj,windows=use.sum(),n=use.sum()*len(m),n_scored=scored.sum()*len(m),
                         both_diff=src,last_diff=dst,reduction_pct=frac(src-dst,src),accuracy_delta_pp=frac(bc-ac,scored.sum()*len(m))))
table('usage_by_subject',rows)
# Independently derive labels at each putative indexing convention.
with zipfile.ZipFile(H/'HAPT_UCI341.zip') as z:
    lab=np.loadtxt(io.BytesIO(z.read('RawData/labels.txt')),dtype=int)
rows=[]
for base in [1,0]:
    for included in [True,False]:
        ss=np.full(len(y),-1)
        for ex,person,cls,L,R in lab:
            if cls>6:continue
            valid=(exp==ex)&(subject==person)&(start>=L-base)&(start+128<=R-base+int(included))
            assert not (ss[valid]>=0).any()
            ss[valid]=cls-1
        if base==1 and included:assert np.array_equal(ss,y)
        r=row(f'base{base}_'+('inclusive' if included else 'exclusive'),primary&(ss>=0),ss)
        r.update(changed_mask=int(((ss!=y)&primary).sum()),added=int(((ss>=0)&(y<0)&primary).sum()),dropped=int(((ss<0)&(y>=0)&primary).sum()))
        rows.append(r);print(r['group'],r['windows'],r['changed_mask'],round(r['accuracy_delta_pp'],4),round(r['reduction_pct'],4))
table('label_sensitivity',rows)

