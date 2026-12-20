"""D25 point-data certification and independent opposite-direction sweep."""
from pathlib import Path
import hashlib,ctypes as ct,json,time,sys,os,subprocess
import numpy as np
from fractions import Fraction as F
from concurrent.futures import ThreadPoolExecutor
R=Path(__file__).resolve().parent
META=json.loads((R/'frozen.json').read_bytes())
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def checked(p):
    assert sha(p)==META[p.name],p.name
    return p
for file in ['PROTOCOL.md','phase.c','reverse.c']:checked(R/file)
if os.name=='nt':
    d=R.parents[2]/'03_Deneyler'/'D25'
    lib=ct.CDLL(str(checked(d/'phase.dll')))
    rev=ct.CDLL(str(checked(d/'reverse.dll')))
else:
    if not (R/'reverse.so').exists():
        subprocess.run(['gcc','-O3','-fPIC','-shared','-ffp-contract=off','-std=c11','reverse.c','-o','reverse.so'],cwd=R,check=True)
    rev=lib=ct.CDLL(str(R/'reverse.so'))
lib.solve.argtypes=[ct.c_int]*4+[ct.c_void_p]*7
lib.replay.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
rev.reverse.argtypes=[ct.c_int]*4+[ct.c_void_p]*8+[ct.c_int]
def ptr(*args):
    assert all(a.flags.c_contiguous for a in args)
    return [a.ctypes.data for a in args]
class Check:
    def __init__(self,a,workers):
        self.G=np.ascontiguousarray(a['W'].T[:,None,:]*a['q'][None,:,:])
        self.D=-np.diff(self.G,axis=1,append=np.zeros_like(self.G[:,:1]))
        self.b=np.ascontiguousarray(a['bias']*a['q'].sum(0))
        self.Q=2**48
        self.g=np.rint(self.G*self.Q).astype('i8')
        self.d=-np.diff(self.g,axis=1,append=np.zeros_like(self.g[:,:1]))
        self.bq=np.array([round(self.Q*F(float(bb))*sum(map(lambda z:F(float(z)),q))) for bb,q in zip(a['bias'],a['q'].T)],'i8')
        H,T,C=self.G.shape
        assert abs(self.G).max()<2 and 8*max(sum(map(int,abs(self.g[:,:,j]).sum(1)))+abs(int(self.bq[j])) for j in range(C))<2**63
        self.rad=2*(H*T+1)
        self.guard=8*np.finfo('d').eps*(H*T+H+T+16)*(1+np.max(abs(self.G).sum((0,1))+abs(self.b)))
        self.pool=ThreadPoolExecutor(max_workers=workers)
        self.a=a
        self.variation=a['b2']*2
        assert np.max(abs(self.variation-np.stack([abs(self.D[:,:,i,None]-self.D).sum((0,1)) for i in range(C)])))<1e-10
    def exact(self,prob,winner):
        s=time.perf_counter()
        P=np.ascontiguousarray(prob.transpose(0,2,1))
        N,H,T=P.shape;C=len(self.b)
        w=np.ascontiguousarray(winner,'i4')
        assert P.dtype==np.float64 and w.shape==(N,)
        scores=np.empty((N,C)); codes=np.empty((N,H,C),'u1')
        low=np.empty((N,C),'i8'); qrep=np.empty_like(low)
        z=np.empty_like(P,'u1'); ctr=np.empty_like(z);approx=np.empty((N,H))
        sl=[slice(j,min(N,j+2)) for j in range(0,N,2)]
        def solve(i):
            assert lib.solve(len(P[i]),H,T,C,*ptr(P[i],self.G,self.D,self.b,w[i],scores[i],codes[i]))==0
        list(self.pool.map(solve,sl))
        ii=np.arange(N);scores[ii,w]=np.inf
        rival=scores.argmin(1)
        picked=np.ascontiguousarray(codes[ii,:,rival])
        def replay(i):
            assert lib.replay(len(P[i]),H,T,*ptr(P[i],picked[i],z[i],ctr[i],approx[i]))==0
            assert rev.reverse(len(P[i]),H,T,C,*ptr(P[i],self.g,self.d,self.bq,w[i],low[i],picked[i],qrep[i]),0)==0
        list(self.pool.map(replay,sl))
        assert np.all(low[ii,w]==0)
        scores[ii,w]=0.
        err=float(np.max(abs(low/self.Q-scores)))
        assert err<self.guard
        low[ii,w]=np.iinfo('i8').max
        minimum=low.min(1)
        difference=qrep[ii,w]-qrep[ii,rival]
        assert np.all(difference>=minimum)
        prediction=((z.transpose(0,2,1).astype('d')@self.a['W'].T+self.a['bias'])*self.a['q']).sum(1)
        assert np.max(abs(prediction-qrep/self.Q))<self.guard
        answer=np.where(minimum>self.rad,1,np.where((minimum< -self.rad)&(difference< -self.rad),-1,0))
        assert np.all(prediction.argmax(1)[answer<0]!=w[answer<0])
        return dict(answer=answer,rival=rival,minimum=minimum,margin=difference,code=picked,
                    winner=prediction.argmax(1),error=err,sec=time.perf_counter()-s)
    def close(self):self.pool.shutdown()

