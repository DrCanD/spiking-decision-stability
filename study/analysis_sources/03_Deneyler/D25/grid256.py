"""SHD 71001 only. Grid u=m/256 exactly; secondary analysis."""
import os
for t in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[t]='1'
from pathlib import Path
import numpy as np,sys,json,time,csv
from fractions import Fraction as F
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT))
from phase import solve
from analyze import scores,sha
a0=ROOT/'SHD_71001'
out=a0/'grid256';out.mkdir(exist_ok=True)
start=time.perf_counter()
meta=json.loads((a0/'forward.json').read_text())
assert sha(a0/'p_last.npy')==meta['p_sha'] and sha(a0/'readout.npz')==meta['readout_sha']
a=np.load(a0/'readout.npz'); p=np.load(a0/'p_last.npy',mmap_mode='r')
v=np.load(a0/'phase.npz')
N,T,H=p.shape; W=a['W'];q=a['q'];bias=a['bias'];b=q.sum(0)*bias;G=np.ascontiguousarray(W.T[:,None,:]*q[None,:,:])
w=v['winner'];ids=v['ids'];tol=json.loads((a0/'report.json').read_text())['guard']
r=np.empty_like(v['min_by_rival']);j=np.empty(N,int);m=np.empty((N,H),'B');S=np.empty((N,len(b)))
fixes=0;scan=0;groups=[];sub_ids=[]
for off in range(0,N,64):
    I=slice(off,min(off+64,N));P=np.ascontiguousarray(p[I].transpose(0,2,1))
    # The absolute error of 100 nonnegative partial sums at p<=1 multiplied
    # by 256 is below 3e-10. Resolve every near-integer with exact fractions.
    A=np.cumsum(P,axis=-1)*256
    L=np.floor(A).astype('i')
    border=np.argwhere((abs(A-np.rint(A))<=1e-8).any(2))
    for ii,h in border:
        x=F(0)
        for t,y in enumerate(P[ii,h]):
            x+=F(float(y));L[ii,h,t]=(x*256)//1
    fixes+=len(border)
    # floor(P+m/256) = floor((floor(256P)+m)/256). The resulting prefixes
    # define an exact 1/256-spaced surrogate with identical grid decisions.
    Pgrid=np.diff(L,axis=2,prepend=0)/256.
    R,J,K,Z,C,_,t1,_=solve(Pgrid,G,b,w[I])
    r[I]=R;j[I]=J;scan+=t1
    x=np.take_along_axis(L,(np.maximum(K.astype('i')-1,0))[:,:,None],2)[:,:,0]
    M=np.where(K==0,0,256-(x%256))
    assert M.min()>=0 and M.max()<256
    assert np.array_equal(np.diff((L+M[:,:,None])//256,axis=2,prepend=0),Z)
    m[I]=M
    S[I]=scores(Z,W,q,bias)
    ix=np.flatnonzero(v['adverse'][I])
    sub_ids.extend(ix+off);groups.append(L[ix])
lo=r.min(1);rows=np.arange(N);bad=lo< -tol;good=lo>tol
assert np.max(abs(S[rows,w]-S[rows,j]-lo))<tol
assert np.all(S.argmax(1)[bad]!=w[bad]) and np.all(S.argmax(1)[good]==w[good])
assert np.all(r[rows[:,None],np.where(np.arange(r.shape[1])[None,:]==w[:,None],j[:,None],np.arange(r.shape[1]))]+tol>=np.where(np.isinf(v['min_by_rival']),-np.inf,v['min_by_rival']))
def near(cond):
    t=np.argmin(np.where(cond,abs(lo),np.inf))
    return dict(id=int(ids[t]),margin=float(lo[t])) if cond.any() else None
def show(t):
    return dict(id=int(ids[t]),margin=float(lo[t]),w=int(w[t]),j=int(j[t]),dest=int(S[t].argmax()),unique_grid_offsets=int(len(np.unique(m[t]))))
report=dict(n=N,passed=int(good.sum()),negative=int(bad.sum()),uncertain=int((~good&~bad).sum()),new_good=int((good&v['adverse']).sum()),minimal_negative=near(bad),minimal_positive=near(good),id5=show(np.where(ids==5)[0][0]),guard=tol,exact_near_rows=fixes,solver_seconds=scan,elapsed_seconds=time.perf_counter()-start)
print(report,flush=True)
np.savez(out/'grid.npz',ids=ids,winner=w,minimum=r,rival=j,phase_numerator=m,replay=S,passed=good,adverse=bad)
with (out/'records.csv').open('w',newline='') as f:
    cw=csv.writer(f);cw.writerow('id winner rival destination margin passed adverse'.split());cw.writerows(zip(ids,w,j,S.argmax(1),lo,good.astype(int),bad.astype(int)))
# Independent enumeration of all 256 candidate phases for each neuron of every
# continuously adverse case, restricted here to its grid-worst rival.
grid=np.arange(256,dtype='i')
worst=0.
for n,L in zip(sub_ids,np.concatenate(groups)):
    g=G[:,:,w[n]]-G[:,:,j[n]]
    trains=np.diff((L[:,None,:]+grid[None,:,None])//256,axis=2,prepend=0).astype('d')
    vals=(trains@g[:,:,None])[:,:,0]
    independent=b[w[n]]-b[j[n]]+vals.min(1).sum()
    worst=max(worst,abs(independent-lo[n]))
assert worst<tol
report.update(independent_max_error=float(worst),independent_rows=len(sub_ids),total_seconds=time.perf_counter()-start)
(out/'grid.json').write_text(json.dumps(report,indent=2))
print(report)
