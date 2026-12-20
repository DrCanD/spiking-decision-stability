"""D48c. Recompute session counts and paired classification totals. No fitting."""
import os
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[name]='1'
os.environ['CUDA_VISIBLE_DEVICES']='-1'
from pathlib import Path
import sys,csv
import numpy as np
import frozen as m
DEN=1<<1074
HALF=DEN//2
HASH={'fixed':'fc2a821816eb96c07305e65d3dd51b6dec963cc245e13c5943239b38f67fb80c',
      'detected':'dffcd2cee28e8f37117c0ea168a15797666346369f28d3ce0d7577e44047925b'}

def write(path,records):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

def stepwise(p,age):
    a,b=np.empty_like(p),np.empty_like(p)
    for j,step in enumerate(age):
        if step==0:
            u=np.full(32,.5)
        v=np.full(32,.5)
        for t in range(16):
            v+=p[j,t]
            u+=p[j,t]
            a[j,t]=v>=1.
            b[j,t]=u>=1.
            u-=b[j,t]
            v-=a[j,t]
    return a,b

def exact(p,reset,carry):
    # Every nonnegative binary64 is an integer multiple of 2^-1074.
    assert p.dtype==np.float64 and np.all((p>=0)&(p<=1))
    bits=p.view('uint64')
    expo=(bits>>52).astype('int64')
    mant=(bits&((1<<52)-1))+((expo>0).astype('uint64')<<52)
    shifted=mant.astype(object)<<np.maximum(expo-1,0).astype(object)
    mass=shifted.sum(axis=1)
    # Round each window independently under reset. Round the full session once for carry.
    ideal_reset=((mass+HALF)//DEN).sum(axis=0)
    total=mass.sum(axis=0)
    ideal_carry=(total+HALF)//DEN
    assert np.array_equal(ideal_reset,reset) and np.array_equal(ideal_carry,carry)
    for j in range(32):
        a=int(reset[j])
        b=int(carry[j])
        e=abs(a*DEN-total[j])
        f=abs(b*DEN-total[j])
        assert f<=HALF and e>=f
        yield dict(neuron=j+1,reset_total=a,carry_total=b,probability_mass=total[j]/DEN,
                   reset_abs=e/DEN,carry_abs=f/DEN,reset_over=int(e>HALF),carry_over=int(f>HALF))

def evaluate(view,path,output,comparators):
    assert m.sha(path)==HASH[view]
    a=np.load(path)
    ii=(a['lane']==0) if view=='fixed' else np.ones(len(a['x']),bool)
    x=a['x'][ii].astype('d').repeat(2,axis=1)
    user,session,y,start=[a[k][ii] for k in ('user','session','label','start')]
    groups=m.groups(session)
    age=np.concatenate([np.arange(g.stop-g.start) for g in groups])
    assert len(groups)==19 and len(np.unique(user))==9
    assert np.all((np.diff(start)>=128)|(age[1:]==0))
    assert (len(x),(y>=0).sum())==((2531,1440) if view=='fixed' else (592,359))
    if comparators:
        d41=np.load(comparators[0]/(view+'_predictions.npz'))
        assert list(d41['modes'])==['center','last','both']
        with comparators[1].open() as f:
            d40={(int(r['participant']),int(r['seed'])):r for r in csv.DictReader(f)}
    users=sorted(np.unique(user))
    cells,rows=[],[]
    for seed in m.SEEDS:
        w,_=m.weights(seed)
        tracker=[]
        p=m.layer(w,x,0)
        assert p.shape==(len(x),16,32)
        reset=m.bits(p,'reset',age,tracker)
        carry=m.bits(p,'carry',age,tracker)
        check1,check2=stepwise(p,age)
        assert np.array_equal(check1,reset) and np.array_equal(check2,carry)
        del check1,check2
        sids={}
        for g in groups:
            person=users.index(user[g.start])+1
            assert (user[g]==user[g.start]).all()
            sids[person]=sids.get(person,0)+1
            for rec in exact(p[g],reset[g].sum((0,1)),carry[g].sum((0,1))):
                cells.append(dict(participant=person,session=sids[person],seed=seed,windows=g.stop-g.start,**rec))
        p2=m.layer(w,reset,1)
        p2alt=m.layer(w,carry,1)
        def labels(prob,kind):
            out=m.read(w,m.bits(prob,kind,age,tracker))
            assert np.isfinite(out).all()
            return out.argmax(1)
        pred=dict(reset=labels(p2,'reset'),last=labels(p2,'carry'),
                  first=labels(p2alt,'reset'),both=labels(p2alt,'carry'))
        if comparators:
            matched=np.stack([pred[k] for k in ('reset','last','both')])
            assert np.array_equal(matched,d41[f'frozen_{seed}'])
            if view=='fixed' and len(comparators)>2:
                original=np.load(comparators[2]/f'stream_{seed}.npz')
                modes=list(original['names'])
                for k in ('reset','last','first','both'):
                    index=modes.index('center' if k=='reset' else k)
                    assert np.array_equal(original['pred'][index,ii],pred[k])
        for i,u in enumerate(users,1):
            mask=user==u
            stable=mask&(y>=0)
            row=dict(participant=i,seed=seed,windows=int(mask.sum()),initial=int((mask&(age==0)).sum()),
                     stable=int(stable.sum()))
            for k,v in pred.items():
                assert np.array_equal(v[age==0],pred['reset'][age==0])
                row[k+'_correct']=int(np.sum((v==y)&stable))
                if k!='reset':
                    changed=v!=pred['reset']
                    row[k+'_changes']=int(np.sum(changed&mask))
                    row[k+'_stable_changes']=int(np.sum(changed&stable))
                    row[k+'_gains']=int(np.sum((v==y)&changed&stable))
                    row[k+'_losses']=int(np.sum((pred['reset']==y)&changed&stable))
            if comparators and view=='detected':
                assert all(int(d40[i,seed][k])==v for k,v in row.items())
            rows.append(row)
        print(view,seed,'checked',flush=True)
    write(output/f'{view}_counts.csv',cells)
    write(output/f'{view}_decisions.csv',rows)
    for k in ('reset_abs','carry_abs'):
        v=np.array([r[k] for r in cells])
        print(view,k,'n, mean, median, above, max',len(v),v.mean(),np.median(v),sum(v>.5),v.max(),flush=True)
    print(view,{k:sum(r[k] for r in rows) for k in rows[0] if k not in ('participant','seed')},flush=True)

if __name__=='__main__':
    assert len(sys.argv) in (5,7,8),'replay.py WEIGHTS FIXED DETECTED OUTPUT [D41_PRIVATE D40_POLICIES [FIXED_RUNS]]'
    out=Path(sys.argv[4])
    out.mkdir(exist_ok=True,parents=True)
    for j,view in enumerate(('fixed','detected')):
        evaluate(view,Path(sys.argv[2+j]),out,list(map(Path,sys.argv[5:])))
