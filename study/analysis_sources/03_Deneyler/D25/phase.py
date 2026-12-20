import numpy as np, ctypes as ct
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter
lib=ct.CDLL(str(Path(__file__).with_suffix('.dll')))
lib.solve.argtypes=[ct.c_int]*4+[ct.c_void_p]*7
lib.replay.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
def solve(p,G,bias,w,threads=6):
    # B,H,T and H,T,C
    p,G,bias,w=[np.ascontiguousarray(a,dtype=dt) for a,dt in zip((p,G,bias,w),('d','d','d','i'))]
    N,H,T=p.shape;C=len(bias)
    assert G.shape==(H,T,C) and w.shape==(N,) and H*T*N<2**31
    d=-np.diff(G,axis=1,append=np.zeros_like(G[:,:1]))
    r=np.empty((N,C));k=np.empty((N,H,C),'B')
    z=np.empty_like(p,dtype='B');center=np.empty_like(z); u=np.empty((N,H))
    def worker(s):
        err=lib.solve(s.stop-s.start,H,T,C,*[a.ctypes.data for a in (p[s],G,d,bias,w[s],r[s],k[s])])
        if err:raise ValueError(err)
    def replay(s):
        err=lib.replay(s.stop-s.start,H,T,*[a.ctypes.data for a in (p[s],code[s],z[s],center[s],u[s])])
        if err:raise ValueError(err)
    slices=[slice(i,min(i+8,N)) for i in range(0,N,8)]
    start=perf_counter()
    with ThreadPoolExecutor(max_workers=threads) as pool:
        list(pool.map(worker,slices))
        r[np.arange(N),w]=np.inf
        j=r.argmin(1)
        code=np.ascontiguousarray(k[np.arange(N),:,j])
        t1=perf_counter()
        list(pool.map(replay,slices))
    return r,j,code,z,center,u,t1-start,perf_counter()-t1

def brute():
    from itertools import product
    from fractions import Fraction as F
    rng=np.random.default_rng(72501)
    cases=[[[0,1,0,1],[.25,.5,.25,0]],[[.5,1,0,.25],[1,.75,.5,.5]],[[.5,2**-1074,.5,1],[1,2**-100,.5,0]],[[0,0,0,0],[0,0,0,0]]]
    for i in range(128):
        cases.append(rng.integers(0,17,size=(2,4))/16)
    for l,x in enumerate(cases):
        p=np.array(x,dtype='d')
        G=rng.integers(-4,5,(2,4,4))/4
        b=rng.integers(-4,5,4)/4
        if l==3:b[:]=0
        w=l%4
        r,j,code,z,center,u,*_=solve(p[None],G,b,[w],1)
        seq=[]
        for i,row in enumerate(p):
            P=np.cumsum([F(float(a)) for a in row])
            grid={F(0)}|{1-(x%1) for x in P if x%1}
            def train(v):return np.diff([0]+[int(x+v) for x in P])
            seq.append([train(v) for v in grid])
            assert np.array_equal(center[0,i],train(F(1,2)))
            t=code[0,i]
            assert np.array_equal(z[0,i],train(1-P[t-1]%1 if t else F(0)))
        scores=np.array([b+np.einsum('ht,htc->c',pair,G) for pair in product(*seq)])
        lo=(scores[:,w,None]-scores).min(0);lo[w]=np.inf
        assert np.array_equal(r[0],lo)
        replay=b+np.einsum('ht,htc->c',z[0],G)
        assert replay[w]-replay[j[0]]==lo.min()
    print('PASS',len(cases),'tiny exhaustive cases')
if __name__=='__main__':brute()
