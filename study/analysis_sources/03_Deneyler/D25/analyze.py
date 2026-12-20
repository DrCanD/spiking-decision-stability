"""Frozen last-layer search. No network rerun required."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import sys,numpy as np,json,time,csv,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phase import solve
def sha(f):
    with f.open('rb') as a:return hashlib.file_digest(a,'sha256').hexdigest()
def counts(y,w,x):
    m=w!=x;a=w==y;b=x==y
    return dict(changed=int(m.sum()),lost=int((a&~b).sum()),gained=int((~a&b).sum()),wrong_other=int((~a&~b&m).sum()),correct=int(b.sum()))
def scores(z,W,q,bias):
    return ((z.transpose(0,2,1).astype('d')@W.T+bias)*q).sum(1)
def run(name):
    out=HERE/name;t0=time.perf_counter()
    meta=json.loads((out/'forward.json').read_text())
    assert sha(out/'p_last.npy')==meta['p_sha'] and sha(out/'readout.npz')==meta['readout_sha']
    a=np.load(out/'readout.npz');p=np.load(out/'p_last.npy',mmap_mode='r')
    N,T,H=p.shape;ids=a['ids'];labels=a['labels'];speaker=a['speaker']
    W=a['W'];q=a['q'];bias=a['bias'];b=q.sum(0)*bias;C=len(b)
    G=np.ascontiguousarray(W.T[:,None,:]*q[None,:,:])
    d=-np.diff(G,axis=1,append=np.zeros_like(G[:,:1]))
    # Conservative absolute guard for fixed binary64 coefficient and probability inputs.
    scale=(np.abs(G).sum((0,1))+np.abs(b)).max()
    tol=8*np.finfo('d').eps*(H*T+T+H+16)*(1+scale)
    b2=np.empty((C,C))
    for c in range(C):b2[c]=np.abs(d[:,:,c,None]-d).sum((0,1))/2
    mf=a['mf'];mix=a['mixed'];orig=a['rounded'];w=mf.argmax(1)
    rows=np.arange(N);center=orig.argmax(1)
    M=mix[rows,w,None]-mix;M[rows,w]=np.inf
    B=b2[w]
    m1=(M-B).min(1);m2=(M-2*B).min(1)
    J=np.empty(N,int); R=np.empty((N,C));code=np.empty((N,H),dtype='B')
    u=np.empty((N,H));Wit=np.empty((N,C));Cent=np.empty_like(Wit)
    search=replay=0.; center_err=0;werror=0;gaptmp=[]
    for off in range(0,N,128):
        I=slice(off,min(N,off+128))
        P=np.ascontiguousarray(p[I].transpose(0,2,1))
        r,j,k,z,h,ph,t1,t2=solve(P,G,b,w[I])
        search+=t1;replay+=t2
        R[I]=r;J[I]=j;code[I]=k;u[I]=ph
        Wit[I]=scores(z,W,q,bias);Cent[I]=scores(h,W,q,bias)
        exact_mid=np.floor(np.cumsum(P,axis=2)+ph[:,:,None])
        gaptmp.extend((np.diff(exact_mid,axis=2,prepend=0)!=z).any((1,2)).tolist())
        if N>10000 and (off+128)%1024==0:
            msg=f'{name} {off+128}/{N} {time.perf_counter()-t0:.3f} s'
            with (out/'phase.log').open('a') as log: print(msg,file=log)
            print(msg,flush=True)
    lo=R[rows,J];replay_margin=Wit[rows,w]-Wit[rows,J]
    wr=Wit.argmax(1)
    center_err=float(np.max(abs(Cent-orig)))
    werror=float(np.max(abs(lo-replay_margin)))
    assert center_err<tol and werror<tol,(center_err,werror,tol)
    assert np.all(Cent.argmax(1)==center)
    unique=(mf[rows,w]-np.partition(mf,-2,axis=1)[:,-2])>tol
    good=(lo>tol)&unique;bad=(lo < -tol)&unique;amb=~(good|bad)
    assert np.all((w!=wr)[bad]) and np.all((w==wr)[good]) and np.all((w==center)[good])
    assert not (bad&(m2>tol)).any() and not ((w!=center)&(m1>tol)).any()
    assert np.all((lo>=m2-tol))
    def stats(s):
        n=lambda m:int(np.count_nonzero(m&s))
        return dict(n=int(s.sum()),M_gt_2B=n(m2>tol),M_gt_B=n(m1>tol),sharp=n(good),adverse=n(bad),uncertain=n(amb),
                    added_over_2B=n(good&(m2<=tol)),added_over_B=n(good&(m1<=tol)),
                    center_test_but_adverse=n((m1>tol)&bad),center_agrees_but_adverse=n((w==center)&bad),
                    sharp_error=n(good&(w!=labels)),mf_correct=n(w==labels),
                    center=counts(labels[s],w[s],center[s]),worst_replay=counts(labels[s],w[s],wr[s]),
                    nearest_to_zero=float(abs(lo[s]).min()),most_adverse=float(lo[s].min()),
                    rounded_midpoint_mismatch=n(np.array(gaptmp)))
    report=dict(model=name,all=stats(np.ones(N,bool)),held=stats(a['held']),guard=tol,score_scale=scale,center_replay_max_abs=center_err,worst_replay_max_abs=werror,
                solve_seconds=search,replay_seconds=replay,all_seconds=time.perf_counter()-t0)
    print(name,report['all'],tol,werror,search,report['all_seconds'],flush=True)
    np.savez(out/'phase.npz',ids=ids,winner=w,b2=b2,M=M,m1=m1,m2=m2,min_by_rival=R,rival=J,code=code,phase_display=u,worst_scores=Wit,sharp=good,adverse=bad,uncertain=amb,midpoint_mismatch=gaptmp)
    with (out/'records.csv').open('w',newline='') as f:
        cw=csv.writer(f);cw.writerow('id speaker held label winner center M_gt_2B M_gt_B slack_2B slack_B sharp adverse uncertain min_margin rival worst_replay witness_margin midpoint_approx_mismatch'.split())
        cw.writerows(zip(ids,speaker,a['held'].astype(int),labels,w,center,(m2>tol).astype(int),(m1>tol).astype(int),m2,m1,good.astype(int),bad.astype(int),amb.astype(int),lo,J,wr,replay_margin,gaptmp))
    report['hashes']={k:sha(out/k) for k in ['phase.npz','records.csv','forward.json']}
    (out/'report.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    for name in sys.argv[1:]:run(name)
