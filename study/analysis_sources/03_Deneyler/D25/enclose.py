"""Reverse integer sweep and deterministic coefficient enclosures, after FP64 search."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import sys,numpy as np,ctypes as ct,time,json,hashlib
from fractions import Fraction as F
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
HERE=Path(__file__).resolve().parent
lib=ct.CDLL(str(HERE/'reverse.dll'))
lib.reverse.argtypes=[ct.c_int]*4+[ct.c_void_p]*8+[ct.c_int]

def bound(name,grid=False):
    start=time.perf_counter()
    root=HERE/name; out=root/'grid256' if grid else root
    a=np.load(root/'readout.npz')
    s=np.load(out/('grid.npz' if grid else 'phase.npz'))
    p=np.load(root/'p_last.npy',mmap_mode='r')
    N,T,H=p.shape;C=a['W'].shape[0]
    w=np.asarray(s['winner'],dtype='i',order='C')
    codes=np.asarray(s['phase_numerator' if grid else 'code'],dtype='B',order='C')
    assert codes.shape==(N,H) and w.shape==(N,)
    # Q=2^48. Each exact product of the two stored dyadic factors is within
    # 1/Q of its nearest-integer representation after one binary64 multiply.
    Q=2**48
    x=np.ascontiguousarray(a['W'].T[:,None,:]*a['q'][None,:,:])
    assert np.max(abs(x))<2.
    g=np.rint(x*Q).astype('int64')
    b=np.array([round(Q*F(float(bb))*sum(F(float(xx)) for xx in q)) for bb,q in zip(a['bias'],a['q'].T)],dtype='int64')
    d=-np.diff(g,axis=1,append=np.zeros_like(g[:,:1]))
    # Exact integer check via per-channel sums. The worst absolute path is
    # bounded by twice the absolute base mass and four times the jump mass.
    # Each partial sum over a single feature row is safe by 100*2*2^48.
    masses=[sum(map(int,abs(g[:,:,j]).sum(1)))+abs(int(b[j])) for j in range(C)]
    assert 8*max(masses)<2**63
    vals=np.empty((N,C),'int64');rep=np.empty_like(vals)
    def chunk(slc):
        P=np.ascontiguousarray(p[slc].transpose(0,2,1))
        err=lib.reverse(len(P),H,T,C,*[u.ctypes.data for u in (P,g,d,b,w[slc],vals[slc],codes[slc],rep[slc])],int(grid))
        if err:raise ValueError(err)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for offset in range(0,N,1024):
            list(pool.map(chunk,[slice(k,min(N,k+8)) for k in range(offset,min(N,offset+1024),8)]))
            if N>10000:
                with (out/'enclosure.log').open('a') as log: print(offset+1024,time.perf_counter()-start,file=log)
    row=np.arange(N)
    lo=s['minimum' if grid else 'min_by_rival']
    rival=lo.argmin(1)
    check=np.isfinite(lo)
    assert np.all(vals[row,w]==0) and np.all(~check[row,w])
    err=float(np.max(np.abs(vals[check]/Q-lo[check])))
    radius=2*(H*T+1)
    replay=rep[row,w]-rep[row,rival]
    vals[row,w]=np.iinfo('int64').max
    minimum=vals.min(1)
    positive=minimum>radius
    negative=(minimum< -radius) & (replay< -radius)
    assert np.all(replay>=minimum)
    assert np.array_equal(positive,s['passed' if grid else 'sharp']) and np.array_equal(negative,s['adverse'])
    assert np.all(negative|positive)
    dist=abs(minimum)-radius
    data=dict(name=name,grid=grid,n=N,scale=Q,max_mass=max(masses),radius_scaled=radius,margin_radius=radius/Q,
              worst_discrepancy=err,closest_to_zero=int(dist.min())/Q,guaranteed=int(positive.sum()),
              concrete_counterexample=int(negative.sum()),unresolved=int((~(positive|negative)).sum()),rivals=int(check.sum()),
              seconds=time.perf_counter()-start)
    np.savez(out/'integer.npz',min_by_rival=vals,minimal=minimum,replay=replay,radius=radius,scale=Q)
    (out/'integer.json').write_text(json.dumps(data,indent=2))
    print(data,flush=True)
if __name__=='__main__':
    for name in sys.argv[1:]:
        root=HERE/name
        start=time.monotonic()
        while not (root/'report.json').exists():
            if time.monotonic()-start>1500:raise RuntimeError('missing report for '+name)
            time.sleep(3.)
        bound(name)
        if name=='SHD_71001':bound(name,True)
