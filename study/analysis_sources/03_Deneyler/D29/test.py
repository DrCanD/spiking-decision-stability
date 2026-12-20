"""One CPU thread. Prior D25 last-layer snapshots and in-place solver, no model rerun."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
    os.environ[k]='1'
import sys, time, json, csv, hashlib, ctypes as ct
from pathlib import Path
from time import perf_counter as clock
import numpy as np
D=Path(__file__).resolve().parent
A=Path(os.environ.get("D25_ROOT", D.parent/'D25'))
sys.path.insert(0,str(A))
from phase import lib
X=A/'SHD_71001'
sampler=ct.CDLL(str(D/'trials.dll')).trials
sampler.argtypes=[ct.c_int]*5+[ct.c_void_p]*5
def sha(f):
    with f.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def load():
    global G,d,bias,w,P,phase,ref,guards,ids,center,hashes,observed
    start=clock()
    meta=json.loads((X/'forward.json').read_text())
    ref=json.loads((X/'report.json').read_text())
    guards=ref['guard']
    hashes={f.name:sha(f) for f in [X/'p_last.npy',X/'readout.npz',X/'phase.npz',A/'phase.c',A/'phase.py',A/'phase.dll',D/'trials.c',D/'trials.dll',D/'test.py',D/'PROTOKOL.md']}
    assert hashes['p_last.npy']==meta['p_sha'] and hashes['readout.npz']==meta['readout_sha']
    assert hashes['phase.npz']==ref['hashes']['phase.npz']
    a=np.load(X/'readout.npz')
    phase=np.load(X/'phase.npz')
    P=np.ascontiguousarray(np.load(X/'p_last.npy',mmap_mode='r').transpose(0,2,1))
    ids=a['ids']
    w=a['mf'].argmax(1).astype('i')
    center=a['rounded']
    observed=phase['adverse']
    bias=a['q'].sum(0)*a['bias']
    G=np.ascontiguousarray(a['W'].T[:,None,:]*a['q'][None,:,:])
    d=-np.diff(G,axis=1,append=np.zeros_like(G[:,:1]))
    assert P.shape==(1840,256,100) and np.array_equal(phase['winner'],w)
    assert np.array_equal(phase['ids'],ids) and observed.sum()==184 and not phase['uncertain'].any()
    assert G.shape==(256,100,20) and all(x.dtype==np.float64 and x.flags.c_contiguous for x in (P,G,d,bias))
    print('Prepared',P.shape,'in',round(clock()-start,4),'s, including input checks',flush=True)
def ptr(*a):return [x.ctypes.data for x in a]
def exact(n):
    C=len(bias)
    H,T=P.shape[1:]
    out=np.empty((n,C))
    code=np.empty((n,H,C),'B')
    row=np.arange(n)
    start=clock()
    ret=lib.solve(n,H,T,C,*ptr(P,G,d,bias,w,out,code))
    assert not ret,ret
    out[row,w[:n]]=np.inf
    j=out.argmin(1)
    worst=out[row,j]
    chosen=np.ascontiguousarray(code[row,:,j])
    found=worst < -guards
    elapsed=clock()-start
    print('exact',n,'seconds',round(elapsed,4),flush=True)
    assert np.array_equal(found,observed[:n])
    assert np.allclose(out,phase['min_by_rival'][:n],rtol=0,atol=guards)
    assert np.array_equal(chosen,phase['code'][:n])
    return elapsed
def sample(U):
    n,s,h=U.shape
    c=len(bias)
    z=np.empty((n,s,c))
    row=np.arange(n)
    assert U.flags.c_contiguous and U.dtype==np.float64
    start=clock()
    ret=sampler(n,h,100,c,s,*ptr(P,G,bias,U,z))
    assert not ret,ret
    gap=z[row,:,w[:n]]
    z[row,:,w[:n]]=-np.inf
    gap-=z.max(axis=2)
    loss=gap < -guards
    detected=loss.any(axis=1)
    elapsed=clock()-start
    print('sample',n,s,'seconds',round(elapsed,4),flush=True)
    return gap,detected,elapsed
def draw(n,seed,s):
    start=clock()
    u=np.random.Generator(np.random.PCG64(seed)).random((n,s,256))
    return u,clock()-start
def save(name,data):
    (D/name).write_text(json.dumps(data,indent=2)+'\n',encoding='utf8')
def pilot():
    load()
    n=128
    sample(draw(8,72600,8)[0])
    exact(8)
    t=exact(n)
    U,rng=draw(n,72600,128)
    times={s:sample(np.ascontiguousarray(U[:,:s,:]))[2] for s in (1,8,32,128)}
    plan=lambda:2*(1840/n)*(sum(times.values())+t+rng)
    seeds=[72601,72602,72603] if plan()*3<2100 else [72601]
    budgets=list(times)
    while plan()*len(seeds)>2100 and len(budgets)>1:
        del times[budgets.pop()]
    assert plan()*len(seeds)<2100
    record=dict(n=n,seed=72600,exact=t,rng=rng,times=times,seeds=seeds,budgets=budgets,
        predicted_seconds=plan()*len(seeds)/2,planned_with_safety_factor=plan()*len(seeds),hashes=hashes)
    print(record,flush=True)
    save('pilot.json',record)
def replay(n,U):
    # Independent re-evaluation of the first reversal via exact binary64
    # prefix sums in integer units of 2^-1074. Matrix readout uses FP64.
    def val(x):
        a,b=float(x).as_integer_ratio()
        return a << (1075-b.bit_length())
    z=np.zeros_like(P[n])
    for i,seq in enumerate(P[n]):
        cur=val(U[i]);prev=0
        for t,x in enumerate(seq):
            cur+=val(x)
            nxt=cur >> 1074
            z[i,t]=nxt-prev;prev=nxt
    assert np.all((z==0)|(z==1))
    score=bias+np.einsum('ht,htc->c',z,G)
    c=w[n]
    pred=int(score.argmax())
    score_c=score[c]
    score[c]=-np.inf
    return pred,float(score_c-score.max())

def write_csv(name,fields,rows):
    with (D/name).open('w',encoding='utf8',newline='') as stream:
        t=csv.writer(stream,lineterminator='\n')
        t.writerow(fields.split())
        t.writerows(rows)

def run():
    start=clock()
    plan=json.loads((D/'pilot.json').read_text())
    load()
    assert {k:v for k,v in hashes.items() if k!='test.py'}=={k:v for k,v in plan['hashes'].items() if k!='test.py'}
    n=len(P); smax=max(plan['budgets'])
    baseline,mid,ct=sample(np.full((n,1,256),.5))
    assert np.array_equal(mid,center.argmax(1)!=w) and int(mid.sum())==4
    assert not (mid&~observed).any()
    assert not (abs(baseline)<=guards).any()
    exact(8)
    sample(draw(8,72600,8)[0])
    rows=[]; timings=[]; detail=[];stats=[];comb=np.zeros(n,bool)
    near=np.inf
    for rep,seed in enumerate(plan['seeds']):
        print('seed',seed,flush=True)
        u,gen=draw(n,seed,smax)
        assert 0<=u.min() and u.max()<1
        times={}; scans={}
        if rep%2==0:times['exact']=exact(n)
        for s in plan['budgets'][::(-1 if rep%2 else 1)]:
            gap,hit,elapsed=sample(np.ascontiguousarray(u[:,:s,:]))
            times[str(s)]=elapsed
            assert np.isfinite(gap).all()
            assert not (hit&~observed).any()
            scans[s]=gap
        if rep%2==1:times['exact']=exact(n)
        timings.append([seed,gen,*[times[str(s)] for s in plan['budgets']],times['exact']])
        gap=scans[smax]
        near=min(near,float(abs(gap).min()))
        for s in plan['budgets']:
            assert np.array_equal(scans[s],gap[:,:s])
            hit=(scans[s]<-guards).any(1)
            ambiguous=(abs(scans[s])<=guards).any(1)
            rows.append([seed,s,int(hit.sum()),int((observed&~hit).sum()),int(observed.sum()),n,int(ambiguous.sum())])
        first=np.where(hit,(gap<-guards).argmax(1)+1,0)
        diff=[];total_loss=int((gap<-guards).sum())
        for i in range(n):
            pred=margin=''
            if hit[i]:
                a=first[i]-1
                pred,margin=replay(i,u[i,a])
                diff.append(abs(margin-gap[i,a]))
                assert pred!=w[i] and margin < -guards and diff[-1]<guards
            detail.append([seed,ids[i],w[i],int(observed[i]),int(mid[i]),first[i],int((gap[i]<-guards).sum()),float(gap[i].min()),pred,margin])
        comb|=hit
        stats.append(dict(seed=seed,sampled_losses=total_loss,discovered=int(hit.sum()),
                     also_found_at_center=int((hit&mid).sum()),max_first_loss_replay_error=max(diff,default=0.0),
                     min_abs_gap=float(abs(gap).min()),ambiguous_draws=int((abs(gap)<=guards).sum())))
        print('Discovery',rows[-len(plan['budgets']):],stats[-1],flush=True)
        write_csv('discovery.csv','seed budget detected missed adverse total ambiguous',rows)
        write_csv('timing.csv','seed rng '+' '.join('sample_'+str(s) for s in plan['budgets'])+' exact',timings)
        write_csv('recordings.csv','seed recording winner adverse center_loss first_loss losses min_draw_margin first_loss_class replay_margin',detail)
        del u
        assert clock()-start<45*60
    medians=dict(zip(['rng']+['sample_'+str(s) for s in plan['budgets']]+['exact'],np.median(timings,axis=0)[1:].tolist()))
    report=dict(n=n,adverse=int(observed.sum()),center=int(mid.sum()),center_seconds=ct,
          threads=1,guard=guards,python=sys.version,numpy=np.__version__,seeds=plan['seeds'],budgets=plan['budgets'],
          near=near,union_all_seeds=int(comb.sum()),records=stats,medians=medians,input_hashes=hashes,
          wall_seconds=clock()-start,output_hashes={f:sha(D/f) for f in ('discovery.csv','timing.csv','recordings.csv')})
    save('report.json',report)
    print('PASS',medians,'total seconds',report['wall_seconds'],flush=True)

if __name__=='__main__':
    if len(sys.argv)==2 and sys.argv[1]=='pilot':pilot()
    elif len(sys.argv)==2 and sys.argv[1]=='run':run()
    else:raise SystemExit('usage: python -I -B test.py pilot | run')
