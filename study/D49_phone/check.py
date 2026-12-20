"""Verify mask pairing and regenerate participant-level inference from aggregate tables."""
from design import HERE, POLICIES, BUDGETS, SEEDS, REPS, masks, load, save, np, Path
import argparse
from collections import defaultdict

DRAW=np.random.default_rng(4902).integers(0,9,(20000,9))
WEIGHTS=np.eye(9)[DRAW].sum(1)
FIELDS=('windows','stable','sessions','first_reset','changes','stable_changes','correct',
        'gains','losses','error_sum','above_half')
METRICS={'disagreement_pp':('changes','windows',100),'accuracy_pp':('correct','stable',100),
         'mean_abs_events':('error_sum','tuples',1),'above_half_pp':('above_half','tuples',100)}
PAIRS=(('early','random'),('early','late'),('sensitivity','random'),
       ('sensitivity','early'),('uniform','random'))
KEYS=[('shared',0)]+[(p,k) for k in BUDGETS for p in POLICIES]+[('shared',64)]

def calibration():
    rows=load(HERE/'calibration.csv')
    result={}
    for seed in SEEDS:
        part=[r for r in rows if int(r['seed'])==seed]
        assert [int(r['rank']) for r in part]==list(range(1,65))
        assert all(tuple(int(r[k]) for k in ('participants','sessions','windows'))==(4,8,1212) for r in part)
        idx=[int(r['index']) for r in part]
        scores=np.full(64,np.nan)
        scores[idx]=[float(r['score']) for r in part]
        assert np.isfinite(scores).all() and min(scores)>=0
        assert list(np.argsort(-scores,kind='stable'))==idx
        result[seed]=scores
    assert len(rows)==640
    return result

def panel(view,folder,scores):
    rows=load(folder/(view+'_paired.csv'))
    controls=load(folder/(view+'_checks.csv'))
    expected={s:dict(masks(s,scores[s])) for s in SEEDS}
    assert tuple(int(r['seed']) for r in controls)==SEEDS
    for rec in controls:
        n=592 if view=='detected' else 2531
        s=int(rec['seed'])
        ms=list(expected[s].values())
        assert int(rec['distinct_first_masks'])==len({x[:32].tobytes() for x in ms})
        assert int(rec['distinct_masks'])==len({x.tobytes() for x in ms})
        assert int(rec['d48_neurons'])==608 and int(rec['d48_anchors'])==36
        assert int(rec['d41_predictions']) in (0,n*3) and int(rec['stepwise_bits'])==1024*n
        assert float(rec['smallest_distance_to_integer'])>0
    records=defaultdict(dict)
    for r in rows:
        s,i,p,k,t=int(r['seed']),int(r['participant']),r['policy'],int(r['reset']),int(r['rep'])
        assert r['view']==view and 1<=i<=9 and (p,k) in KEYS
        m=expected[s][p,k,t]
        assert m[:32].sum()==int(r['first_reset'])
        assert t not in records[s,i,p,k]
        records[s,i,p,k][t]=np.asarray([float(r[f]) if f=='error_sum' else int(r[f]) for f in FIELDS])
    assert len(rows)==9*sum(map(len,expected.values()))
    data={}
    raw={}
    for p,k in KEYS:
        count=1 if p in ('sensitivity','shared') else REPS
        values=np.array([[[records[s,i,p,k][t] for t in range(1,count+1)]
                           for i in range(1,10)] for s in SEEDS])
        v=dict(zip(FIELDS,values.transpose(3,0,1,2)))
        assert np.isfinite(values).all() and values.min()>=0
        assert (v['gains']+v['losses']<=v['stable_changes']).all()
        assert (v['stable_changes']<=v['changes']).all()
        assert (v['changes']<=v['windows']-v['sessions']).all()
        assert (v['correct']<=v['stable']).all()
        assert (v['above_half']<=v['first_reset']*v['sessions']).all()
        if k==0:
            assert v['above_half'].max()==0 and (v['error_sum']<=16*v['sessions']).all()
        if k==64:
            assert v['changes'].max()==0
        if k==32 and p in ('early','late'):
            assert all((a==a[:,:,:1]).all() for a in v.values())
        raw[p,k]=v
        # Within participant and network, average masks before pooling.
        z={f:v[f].mean(2) for f in FIELDS}
        z['tuples']=z['sessions']*32
        data[p,k]=z
    reset=raw['shared',64]
    for v in raw.values():
        for f in ('windows','stable','sessions'):
            assert (v[f]==reset[f][:1]).all()
        assert (v['correct']-reset['correct']==v['gains']-v['losses']).all()
        for n,source in ((0,raw['shared',0]),(32,reset)):
            for f in ('error_sum','above_half'):
                assert np.where(v['first_reset']==n,v[f]==source[f],True).all()
    anchors=(('shared',0),('early',32),('late',32),('shared',64))
    totals=tuple((data[key]['changes'].sum(),data[key]['correct'].sum()) for key in anchors)
    known={'detected':((959,2744),(204,2925),(952,2754),(0,2947)),
           'fixed':((3661,12056),(800,12603),(3615,12060),(0,12630))}
    assert totals==known[view]
    den=tuple(data['shared',0][f].sum() for f in ('windows','stable','tuples'))
    assert den==dict(detected=(5920,3590,6080),fixed=(25310,14400,6080))[view]
    print(view,len(rows),'matched aggregate rows, anchors verified',totals)
    return data

def collapse(z,axis):
    return {k:(a.mean(axis) if k=='first_reset' else a.sum(axis)) for k,a in z.items()}

def stats(num,den,scale):
    assert num.shape==den.shape==(9,) and min(den)>0
    low,high=np.percentile(scale*(WEIGHTS@num)/(WEIGHTS@den),[2.5,97.5])
    return dict(estimate=scale*num.sum()/den.sum(),lower95=low,upper95=high,
                negative=int(sum(num < -1e-10)),tied=int(sum(abs(num)<=1e-10)),
                positive=int(sum(num > 1e-10)))

def add_tables(view,data,tables):
    person={key:collapse(z,0) for key,z in data.items()}
    for p,k in KEYS:
        z=person[p,k]
        tag=dict(view=view,reset_pct=k*100//64,policy=p)
        for i in range(9):
            tables['subjects'].append(dict(**tag,participant=i+1,**{f:a[i] for f,a in z.items()}))
        pooled=collapse(z,0)
        rec=dict(**tag,**pooled)
        for name,(num,den,scale) in METRICS.items():
            rec[name.replace('_pp','_pct')]=scale*pooled[num]/pooled[den]
        tables['summary'].append(rec)
    for left,right in PAIRS:
        for k in (None,*BUDGETS):
            def obtain(p,f):
                if k is not None:
                    return person[p,k][f]
                return np.mean([person[p,b][f] for b in BUDGETS],0)
            tag=dict(view=view,reset_pct='mean_25_50_75' if k is None else k*100//64,
                     left=left,right=right)
            for name,(num,den,scale) in METRICS.items():
                assert np.array_equal(obtain(left,den),obtain(right,den))
                s=stats(obtain(left,num)-obtain(right,num),obtain(left,den),scale)
                tables['contrasts'].append(dict(**tag,metric=name,**s))
            if (left,right,k)==('early','late',32):
                a=obtain(left,'changes')
                b=obtain(right,'changes')
                tables['relative'].append(dict(view=view,reset_pct=50,early=a.sum(),late=b.sum(),
                    metric='reduction_pct_vs_late',**stats(b-a,b,100)))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folder',type=Path,default=HERE)
    ap.add_argument('--write',action='store_true')
    args=ap.parse_args()
    tables=defaultdict(list)
    scores=calibration()
    for view in ('detected','fixed'):
        add_tables(view,panel(view,args.folder,scores),tables)
    for name,rows in tables.items():
        file=name+'.csv'
        if args.write:
            save(args.folder/file,rows)
        ref=load(HERE/file) if (HERE/file).exists() else load(args.folder/file)
        assert len(rows)==len(ref)
        for a,b in zip(rows,ref):
            assert set(a)==set(b)
            for f,x in a.items():
                if isinstance(x,str):
                    assert x==b[f]
                else:
                    assert abs(float(b[f])-x)<1e-8,(file,f,b[f],x)
        print('verified',file,len(rows))

if __name__=='__main__':
    main()
