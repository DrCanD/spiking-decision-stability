"""Exact count-constrained sweep on the archived real network arrays.
The source tree is opened read-only. Writes only below this script.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import json,time,hashlib,ctypes as ct,sys,argparse
from fractions import Fraction as F
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from itertools import product
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'03_Deneyler/D25'
NAMES=['SHD_71001','SHD_42','SHD_123','SHD_999','SSC_42_full','SSC_123_full','SSC_999_full']
Q=2**48
LIB=ct.CDLL(str(HERE/'timing.dll'))
LIB.fixed_count.argtypes=[ct.c_int]*4+[ct.c_void_p]*9
LIB.verify.argtypes=[ct.c_int]*4+[ct.c_void_p]*7
LIB.replay.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
def call(fn,dims,*arrays):
    assert all(x.flags.c_contiguous for x in arrays)
    code=fn(*dims,*[x.ctypes.data for x in arrays])
    if code:raise RuntimeError(fn.__name__,code)

def block(p,g,d,b,w,debug=False):
    N,H,T=p.shape;C=len(b)
    assert g.shape==d.shape==(H,T,C) and w.shape==(N,) and max(N*H*T,N*H*C,H*T*C)<2**31
    assert p.dtype==np.float64 and g.dtype==d.dtype==b.dtype==np.int64 and w.dtype==np.int32
    v,e,l,rep,orig=np.empty((5,N,C),np.int64)
    codes=np.empty((N,H,C),np.uint8)
    call(LIB.fixed_count,[N,H,T,C],p,g,d,b,w,v,e,l,codes)
    ii=np.arange(N)
    assert np.all(v[ii,w]==0) and np.all(l<=v) and np.all(v<=e)
    l[ii,w]=v[ii,w]=e[ii,w]=np.iinfo(np.int64).max
    j=v.argmin(1); k=np.ascontiguousarray(codes[ii,:,j])
    z=np.empty((N,H,T),np.uint8);h=np.empty_like(z);u=np.empty((N,H))
    call(LIB.replay,[N,H,T],p,k,z,h,u)
    moved=np.empty((N,3),np.int32)
    call(LIB.verify,[N,H,T,C],z,h,g,b,rep,orig,moved)
    assert np.array_equal(rep[ii,w]-rep[ii,j],v[ii,j])
    if debug:return v,e,l,rep,orig,k,moved,z,h
    return v,e,l,rep,orig,k,moved

def brute():
    rng=np.random.default_rng(162405)
    cases=[[[0,1,0,1],[.25,.5,.25,0]],[[.5,1,0,.25],[1,.75,.5,.5]],[[.5,2**-1074,.5,1],[1,2**-100,.5,0]],[[0,0,0,0],[0,0,0,0]],[[.25,.25,1,0],[.25,.75,.25,.75]]]
    for i in range(256):cases.append(rng.integers(0,17,size=(2,4))/16)
    for idx,p in enumerate(cases):
        p=np.asarray(p,dtype='d')
        g=rng.integers(-4,5,(2,4,4),dtype=np.int64); b=rng.integers(-4,5,4,dtype=np.int64)
        if idx==3:b[:]=0
        d=-np.diff(g,axis=1,append=np.zeros_like(g[:,:1]))
        w=idx%4
        v,e,l,rep,orig,k,m,z,h=block(p[None],g,d,b,np.array([w],np.int32),True)
        trains=[];ends=[];relax=b[w]-b
        for i,row in enumerate(p):
            pref=np.cumsum([F(float(x)) for x in row])
            grid={F(0)}|{1-(x%1) for x in pref if x%1}
            def train(u):return np.diff([0]+[int(x+u) for x in pref])
            cen=train(F(1,2))
            seq=[train(u) for u in sorted(grid) if train(u).sum()==cen.sum()]
            trains.append(seq);ends.append((seq[0],seq[-1]))
            assert np.array_equal(h[0,i],cen)
            t=k[0,i]
            assert np.array_equal(z[0,i],train(1-pref[t-1]%1 if t else F(0)))
            assert z[0,i].sum()==cen.sum()
            scores=seq[0]@g[i]
            relax+=scores[w]-scores
            for t in np.flatnonzero(np.cumsum(seq[-1]-seq[0])):
                relax+=np.minimum(0,d[i,t,w]-d[i,t])
        for seq,res in [(trains,v),(ends,e)]:
            scores=np.array([b+np.einsum('ht,htc->c',pair,g) for pair in product(*seq)])
            worst=(scores[:,w,None]-scores).min(0);worst[w]=np.iinfo(np.int64).max
            assert np.array_equal(res[0],worst)
        relax[w]=np.iinfo(np.int64).max
        assert np.array_equal(l[0],relax)
        assert np.array_equal(rep[0],b+np.einsum('ht,htc->c',z[0],g))
    print('PASS tiny rational enumeration',len(cases),flush=True)

def hashfile(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def factors(a):
    W,q,bias=a['W'],a['q'],a['bias']
    x=np.ascontiguousarray(W.T[:,None,:]*q[None,:,:])
    assert np.abs(x).max()<2
    g=np.rint(x*Q).astype(np.int64)
    b=np.array([round(Q*F(float(bb))*sum(F(float(xx)) for xx in col)) for bb,col in zip(bias,q.T)],np.int64)
    d=-np.diff(g,axis=1,append=np.zeros_like(g[:,:1]))
    mass=max(sum(map(int,abs(g[:,:,j]).sum(1)))+abs(int(b[j])) for j in range(len(b)))
    assert 8*mass<2**63
    return g,d,b,mass

def run(name,subset,threads):
    start=time.perf_counter();src=ROOT/name; out=HERE/subset;out.mkdir(exist_ok=True)
    a=np.load(src/'readout.npz');s=np.load(src/'phase.npz');u=np.load(src/'integer.npz')
    meta=json.loads((src/'forward.json').read_text()); m=json.loads((src/'report.json').read_text())
    assert hashfile(src/'readout.npz')==meta['readout_sha'] and hashfile(src/'phase.npz')==m['hashes']['phase.npz']
    P=np.load(src/'p_last.npy',mmap_mode='r')
    N,T,H=P.shape;g,d,b,mass=factors(a);C=len(b)
    w=a['mf'].argmax(1);c=a['rounded'].argmax(1).astype(np.int32); adverse=s['adverse']
    assert np.array_equal(w,s['winner']) and np.array_equal(a['ids'],s['ids']) and not s['uncertain'].any()
    assert not ((w!=c)&~adverse).any()
    sel=np.flatnonzero(adverse if subset=='adverse' else np.ones(N,bool));K=len(sel)
    assert np.all(np.diff(sel)>0) and len(np.unique(a['ids']))==N
    r=2*(T*H+1)
    assert int(u['scale'])==Q and int(u['radius'])==r
    assert np.array_equal(u['minimal']>r,~adverse)
    assert np.all(u['replay'][adverse]<-r)
    def sweep(slc):
        take=sel[slc]
        p=np.ascontiguousarray(P[take].transpose(0,2,1))
        return block(p,g,d,b,c[take])
    v,e,l,rep,orig=np.empty((5,K,C),np.int64);k=np.empty((K,H),np.uint8);n=np.empty((K,3),np.int32)
    with ThreadPoolExecutor(max_workers=threads) as pool:
        for off in range(0,K,512):
            blocks=[slice(i,min(K,i+8)) for i in range(off,min(off+512,K),8)]
            for slc,y in zip(blocks,pool.map(sweep,blocks)):
                v[slc],e[slc],l[slc],rep[slc],orig[slc],k[slc],n[slc]=y
            if K>1000:
                print(name,subset,min(off+512,K),K,'{:.1f}s'.format(time.perf_counter()-start),flush=True)
    same=w[sel]==c[sel]; lmin=l.min(1); emin=e.min(1); vmin=v.min(1)
    assert (v[same]>=u['min_by_rival'][sel[same]]).all()
    assert np.array_equal(orig.argmax(1),c[sel])
    assert np.all(np.diff(np.partition(orig,-2,axis=1)[:,-2:],axis=1)>r)
    err=np.max(abs(orig/Q-a['rounded'][sel]))
    assert err<r/Q
    flip=vmin< -r; cert=vmin>r; unknown=~(flip|cert)
    assert np.array_equal((rep.argmax(1)!=c[sel])[~unknown],flip[~unknown])
    assert (n[flip,0]>0).all() and (n[flip,2]>0).all()
    assert not np.any(flip&~adverse[sel])
    rep_tie=np.diff(np.partition(rep,-2,axis=1)[:,-2:],axis=1)[:,0]<=r
    summary=dict(model=name,subset=subset,total=N,threads=threads,solved=K,carried_robust=N-K,
        all_adverse=int(adverse.sum()),same=int((w==c).sum()),same_adverse=int((adverse&(w==c)).sum()),
        timing_center_flips=int(flip.sum()),timing_same_flips=int((flip&same).sum()),
        timing_diff_flips=int((flip&~same).sum()),timing_certified=int(cert.sum()+N-K),
        timing_unknown=int(unknown.sum()),end_flips=int((emin< -r).sum()),
        relaxed_positive_solved=int((lmin>3*r).sum()),replay_near_tie=int(rep_tie.sum()),
        nearest_to_zero=float(np.min(abs(vmin))/Q),min_per_rival_abs=float(np.min(abs(v))/Q),
        unresolved_rivals=int(np.count_nonzero(abs(v)<=r)),comparisons=K*(C-1),score_err=float(err),
        scale=Q,radius_margin=r/Q,mass=mass,seconds=time.perf_counter()-start)
    print(summary,flush=True)
    np.savez(out/(name+'.npz'),row=sel,id=a['ids'][sel],speaker=a['speaker'][sel],label=a['labels'][sel],
             mf=w[sel],center=c[sel],unrestricted_adverse=adverse[sel],val=v,endpoint=e,relaxed=l,
             replay=rep,original=orig,code=k,movement=n,radius=r,Q=Q)
    (out/(name+'.json')).write_text(json.dumps(summary,indent=2))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--subset',choices=['adverse','all'],default='adverse')
    ap.add_argument('--threads',type=int,default=4);ap.add_argument('--models',nargs='+',choices=NAMES,default=NAMES)
    args=ap.parse_args()
    brute()
    for name in args.models:run(name,args.subset,args.threads)
