"""D49 phone. Evaluate matched masks on frozen HAPT streams. No fitting."""
from design import SEEDS, HERE, masks, load, save, require, np, Path
from calibrate import split
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import argparse,time
import frozen as m

def calibration(path):
    ranks={}
    for row in load(path):
        s,i=int(row['seed']),int(row['index'])
        scores=ranks.setdefault(s,np.full(64,np.nan))
        assert 0<=i<64 and np.isnan(scores[i])
        scores[i]=float(row['score'])
    assert set(ranks)==set(SEEDS)
    for scores in ranks.values():
        assert np.isfinite(scores).all() and (scores>=0).all()
    return ranks

def stream(view,path,test):
    require(path,view)
    with np.load(path) as a:
        keep=(a['lane']==0) if view=='fixed' else slice(None)
        x=a['x'][keep].astype('d').repeat(2,axis=1)
        u,s,y,start=(a[k][keep] for k in ('user','session','label','start'))
    assert set(u)==test and len(test)==9
    person=np.searchsorted(sorted(test),u)
    groups=m.groups(s)
    age=np.concatenate([np.arange(g.stop-g.start) for g in groups])
    assert len(groups)==19 and all((person[g]==person[g.start]).all() for g in groups)
    assert (np.diff(start)[age[1:]>0]>=128).all()
    assert (len(y),sum(y>=0))==dict(detected=(592,359),fixed=(2531,1440))[view]
    return x,person,y,groups,age

def archival(d48,view):
    def file(kind):
        key=view+'_'+kind+'.csv'
        require(d48/key,key)
        return load(d48/key)
    neurons={(int(r['seed']),int(r['participant']),int(r['session']),int(r['neuron'])):r
             for r in file('counts')}
    decisions={(int(r['seed']),int(r['participant'])):r for r in file('decisions')}
    assert len(neurons)==6080 and len(decisions)==90
    return neurons,decisions

def verify_counts(seed,p,r,c,person,groups,neurons):
    # D48 stores absolute errors computed with exact sums of binary64 probabilities.
    err=np.zeros((9,2,32))
    over=np.zeros((9,2,32),int)
    sessions=np.zeros(9,int)
    for g in groups:
        j=person[g.start]
        sessions[j]+=1
        totals=np.stack([z[g].sum(axis=(0,1)) for z in (c,r)])
        mass=p[g].sum(axis=(0,1))
        for i in range(32):
            ref=neurons[seed,j+1,sessions[j],i+1]
            assert int(ref['windows'])==g.stop-g.start
            assert abs(float(ref['probability_mass'])-mass[i])<1e-8
            for b,tag in enumerate(('carry','reset')):
                assert totals[b,i]==int(ref[tag+'_total'])
                a=float(ref[tag+'_abs'])
                assert abs(abs(mass[i]-totals[b,i])-a)<1e-8
                assert (a>.5)==int(ref[tag+'_over'])
                err[j,b,i]+=a
                over[j,b,i]+=int(ref[tag+'_over'])
    assert not over[:,0].any() and (err[:,0]<=err[:,1]).all()
    return err,over,sessions

def explicit(p,mask,age,target):
    # Independent time-step accumulation, without combining entire trajectories.
    state=np.full(32,.5)
    out=np.empty_like(p)
    for i,t in enumerate(age):
        if t==0:
            state.fill(.5)
        else:
            state[mask]=.5
        for j in range(16):
            state+=p[i,j]
            out[i,j]=state>=1
            state-=out[i,j]
    assert np.array_equal(out,target)

def evaluate(seed,w,view,stream_data,archive,ranks,d41):
    x,person,y,groups,age=stream_data
    neurons,decisions=archive
    guard=[]
    p=m.layer(w,x,0)
    r=m.bits(p,'reset',age,guard)
    c=m.bits(p,'carry',age,guard)
    err,over,sessions=verify_counts(seed,p,r,c,person,groups,neurons)
    def per(x):
        return np.bincount(person[x],minlength=9)
    n=per(np.ones(len(y),bool))
    stable=per(y>=0)
    # First-layer columns are independent for the same sensor input. The second
    # layer must be recomputed separately for each distinct upstream trajectory.
    routes=defaultdict(lambda:defaultdict(list))
    for key,mask in masks(seed,ranks):
        routes[mask[:32].tobytes()][mask[32:].tobytes()].append(key)
    predictions={}
    for a,leaves in routes.items():
        first=np.frombuffer(a,dtype=bool)
        z=np.where(first,r,c)
        q=m.layer(w,z,1)
        qr=m.bits(q,'reset',age,guard)
        qc=m.bits(q,'carry',age,guard)
        for b,keys in leaves.items():
            last=np.frombuffer(b,dtype=bool)
            mixed=np.where(last,qr,qc)
            if ('random',32,1) in keys:
                explicit(p,first,age,z)
                explicit(q,last,age,mixed)
            scores=m.read(w,mixed)
            assert np.isfinite(scores).all()
            pred=scores.argmax(axis=1)
            for key in keys:
                predictions[key]=pred
    reset=predictions['shared',64,1]
    last_only=predictions['early',32,1]
    both=predictions['shared',0,1]
    if d41 is not None:
        assert np.array_equal(np.stack([reset,last_only,both]),d41)
    rows=[]
    for (policy,k,rep),mask in masks(seed,ranks):
        pred=predictions[policy,k,rep]
        changes=pred!=reset
        assert not changes[age==0].any()
        counts=dict(windows=n,stable=stable,sessions=sessions,changes=per(changes),
                    stable_changes=per(changes&(y>=0)),correct=per(pred==y),
                    gains=per(changes&(pred==y)),losses=per(changes&(reset==y)))
        select=mask[:32]
        counts['error_sum']=np.where(select,err[:,1],err[:,0]).sum(1)
        counts['above_half']=np.where(select,over[:,1],over[:,0]).sum(1)
        anchor={('shared',64):'reset',('shared',0):'both',
                ('early',32):'last',('late',32):'first'}.get((policy,k))
        for j in range(9):
            row=dict(view=view,participant=j+1,seed=seed,policy=policy,reset=k,rep=rep,
                     first_reset=int(select.sum()),**{f:v[j] for f,v in counts.items()})
            if anchor:
                ref=decisions[seed,j+1]
                assert (n[j],stable[j],sessions[j])==tuple(int(ref[f]) for f in ('windows','stable','initial'))
                for field in ('correct','changes','stable_changes','gains','losses'):
                    expected=0 if anchor=='reset' and field!='correct' else int(ref[anchor+'_'+field])
                    assert row[field]==expected,(view,anchor,seed,j,field)
            rows.append(row)
    return rows,dict(view=view,seed=seed,windows=len(y),stable=sum(y>=0),sessions=len(groups),
        distinct_first_masks=len(routes),distinct_masks=sum(len(a) for a in routes.values()),
        d48_neurons=len(groups)*32,d48_anchors=9*4,d41_predictions=0 if d41 is None else 3*len(y),
        stepwise_bits=2*len(y)*16*32,smallest_distance_to_integer=min(guard))

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ('weights','split','detected','fixed','d48','out'):
        ap.add_argument(key,type=Path)
    ap.add_argument('--d41',type=Path)
    ap.add_argument('--jobs',type=int,choices=(1,2,3),default=2)
    ap.add_argument('--calibration',type=Path,default=HERE/'calibration.csv')
    args=ap.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    start=time.monotonic()
    ranks=calibration(args.calibration)
    ref=calibration(HERE/'calibration.csv')
    assert all(np.array_equal(np.argsort(-ranks[s],kind='stable'),np.argsort(-ref[s],kind='stable'))
               for s in SEEDS)
    _,test=split(args.split)
    weights={s:m.weights(s,args.weights)[0] for s in SEEDS}
    print('calibration and ten frozen networks verified',flush=True)
    for view in ('detected','fixed'):
        data=stream(view,getattr(args,view),test)
        archive=archival(args.d48,view)
        d41={s:None for s in SEEDS}
        if args.d41:
            with np.load(args.d41/(view+'_predictions.npz')) as preds:
                assert list(preds['modes'])==['center','last','both']
                d41={s:preds[f'frozen_{s}'] for s in SEEDS}
        rows,audit=[],[]
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            jobs=[pool.submit(evaluate,s,weights[s],view,data,archive,ranks[s],d41[s]) for s in SEEDS]
            for job in jobs:
                rec,check=job.result()
                rows.extend(rec)
                audit.append(check)
                print(view,check['seed'],'verified at',round(time.monotonic()-start,2),'s',flush=True)
        save(args.out/(view+'_paired.csv'),rows)
        save(args.out/(view+'_checks.csv'),audit)

if __name__=='__main__':
    main()
