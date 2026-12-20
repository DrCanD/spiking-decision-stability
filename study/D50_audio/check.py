"""Offline D50/D50b verification from anonymous speaker aggregates (NumPy only)."""
from pathlib import Path
import os,csv,sys
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import numpy as np
ROOT=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
def load(name):
    with (ROOT/name).open(encoding='utf8') as f:return list(csv.DictReader(f))
def emit(name,rows):
    path=ROOT/name
    if path.exists():
        target=load(name)
        assert len(target)==len(rows)
        for i,(a,b) in enumerate(zip(rows,target)):
            assert set(a)==set(b)
            for k,v in a.items():
                if isinstance(v,str):assert b[k]==v
                else:assert abs(float(b[k])-v)<1.e-8,(i,k)
    else:
        with path.open('w',newline='',encoding='utf8') as f:
            w=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
            w.writeheader();w.writerows(rows)
def extract(row):
    return {k:float(v) for k,v in row.items() if k!='reset'}
def check_alignment(a,r,w,prefix=''):
    v=lambda k:a[prefix+k]
    assert v('edits')==v('substitutions')+v('insertions')+v('deletions')
    assert r==v('matches')+v('substitutions')+v('deletions')
    if w is not None:assert w==v('matches')+v('substitutions')+v('insertions')
d=load('detector.csv')
assert len(d)==113 and [int(a['speaker']) for a in d]==list(range(1,114))
for q in d:
    a=extract(q)
    assert a['triggers']==a['windows']+a['empty']
    assert a['initial']+a['zero_output']==a['records']
    check_alignment(a,a['reference'],a['triggers'],'trigger_')
    check_alignment(a,a['reference'],None,'greedy_')
D={k:np.array([float(q[k]) for q in d]) for k in d[0]}
assert D['records'].sum()==6211 and D['reference'].sum()==26087
assert D['windows'].sum()==24934 and D['initial'].sum()==6208
masks=load('masks.csv')
assert len(masks)==120
for a in masks:
    m=a['mask'];seed=int(a['seed']);r=int(a['replicate']);k=a['reset']
    assert len(m)==64 and set(m)<=set('01')
    assert m.count('1')==dict(all=64,none=0).get(k,32)
    if k in ('random','equal'):
        p=np.random.default_rng([5002,seed,r]).permutation(64)
        expected=p[:32] if k=='random' else np.r_[p[p<32][:16],p[p>=32][:16]]
        assert sorted(expected)==[j for j,x in enumerate(m) if x=='1']
    if k in ('first','last'):assert m[:32]==('1' if k=='first' else '0')*32
boot=np.random.default_rng(5003).integers(0,113,size=(20000,113))
W=np.stack([np.bincount(b,minlength=113) for b in boot]).astype('float64')
rows=[]
def record(panel,reset,metric,num,den,scale=100.):
    ratio=scale*num.sum()/den.sum()
    lo,hi=np.percentile(scale*(W@num)/(W@den),[2.5,97.5])
    rows.append(dict(panel=panel,reset=reset,metric=metric,numerator=float(num.sum()),
        denominator=int(den.sum()),estimate=float(ratio),low=float(lo),high=float(hi)))
for metric,name in [('trigger_count_exact','trigger_count_exact_pct'),('window_exact','window_count_exact_pct'),
                    ('trigger_abs_error','count_mae'),('zero_trigger','no_trigger_pct')]:
    record('detector','timing',name,D[metric],D['records'],1 if name=='count_mae' else 100)
record('detector','timing','added_nominal_ms',D['delay_frames'],D['windows'],20)
for source in ['greedy','trigger']:
    record('detector',source,'cer_pct',D[source+'_edits'],D['reference'])
    record('detector',source,'exact_pct',D[source+'_exact'],D['records'])
    record('detector',source,'edits_per_record',D[source+'_edits'],D['records'],1.)
    for k in ['matches','substitutions','deletions','insertions']:
        record('detector',source,k+'_per_100',D[source+'_'+k],D['reference'])
policies=['all','none','first','last','random','equal']
def aggregate(file,size):
    out={k:{field:np.zeros(113) for field in ['changed','affected','exact','edits','matches','substitutions',
        'deletions','insertions','abs_error','above_half']} for k in policies}
    seen=set()
    for r in load(file):
        q=extract(r)
        u=int(q['speaker'])-1
        k=r['reset']
        i=int(q['seed'])-129001
        j=int(q['replicate'])
        if i>=size:continue
        assert 0<=i<size and 0<=u<113
        assert (j in (1,2,3,4) if k in ('random','equal') else j==0)
        assert (k,i,j,u) not in seen
        seen.add((k,i,j,u))
        check_alignment(q,D['reference'][u],D['windows'][u])
        assert 0<=q['changed']<=D['windows'][u]-D['initial'][u]
        assert q['affected']<=min(q['changed'],D['records'][u])
        assert q['above_half']<=32*D['records'][u]
        if k=='all':assert q['changed']==0
        if k in ('none','last'):assert q['maximum']<=.5 and q['above_half']==0
        for field,a in out[k].items():a[u]+=q[field]/(4 if j else 1)
    assert len(seen)==113*size*12
    for field in ('abs_error','above_half'):
        assert np.array_equal(out['all'][field],out['first'][field])
        assert np.array_equal(out['none'][field],out['last'][field])
    return out
main=aggregate('policy_cells.csv',10)
groups=[('D50',main,10)]
if (ROOT/'adapted_cells.csv').exists():
    same=aggregate('policy_cells.csv',3)
    adapted=aggregate('adapted_cells.csv',3)
    groups.extend([('D50_matched',same,3),('D50b',adapted,3)])
for panel,a,s in groups:
    den={'changed':D['windows']*s,'affected':D['records']*s,'exact':D['records']*s,
        'edits':D['reference']*s,'abs_error':D['records']*32*s,'above_half':D['records']*32*s}
    label={'changed':'change_pct','affected':'affected_record_pct','exact':'exact_pct',
           'edits':'cer_pct','abs_error':'count_mae','above_half':'count_above_half_pct'}
    for q in policies:
        v=a[q]
        for k in den:
            scale=1. if k=='abs_error' else 100.
            record(panel,q,label[k],v[k],den[k],scale)
        record(panel,q,'later_change_pct',v['changed'],(D['windows']-D['initial'])*s)
        record(panel,q,'edits_per_record',v['edits'],den['exact'],1.)
        for k in ['matches','substitutions','deletions','insertions']:
            record(panel,q,k+'_per_100',v[k],den['edits'])
        if q!='all':
            for k in ('exact','edits'):
                record(panel,q+'-all',label[k].replace('_pct','_pp'),v[k]-a['all'][k],den[k])
        if q not in ('first','all'):
            for k in ('changed','edits','exact','abs_error'):
                record(panel,'first-'+q,label[k].replace('_pct','_pp'),a['first'][k]-v[k],den[k],1. if k=='abs_error' else 100.)
        if panel=='D50b':
            for k in ('changed','edits','exact','abs_error'):
                record('adapted-original',q,label[k].replace('_pct','_pp'),v[k]-same[q][k],den[k],1. if k=='abs_error' else 100.)
    record(panel,'all-none','count_mae',a['all']['abs_error']-a['none']['abs_error'],den['abs_error'],1.)
    record(panel,'all-none','count_above_half_pp',a['all']['above_half']-a['none']['above_half'],den['above_half'])
for a in rows:
    if a['panel'] in ['D50','D50b','detector'] and a['metric'] in ('change_pct','cer_pct','exact_pct','count_mae','change_pp'):
        print(a['panel'],a['reset'],a['metric'],round(a['estimate'],4),round(a['low'],4),round(a['high'],4))
emit('summary.csv',rows)
print('Verified',len(rows),'speaker-clustered estimates')
