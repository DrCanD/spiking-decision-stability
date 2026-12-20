"""Replay saved u values from input on the CPU. Track integer margins for the proposed class."""
from search import *
import ctypes as ct
from fractions import Fraction as Rat
from concurrent.futures import ThreadPoolExecutor
lib=ct.CDLL(str(ROOT/'grid.dll'))
lib.grid_spikes.argtypes=[ct.c_int]*2+[ct.c_void_p]*3
def replay_grid(p,u):
    p=np.ascontiguousarray(p.transpose(0,2,1));u=np.ascontiguousarray(u)
    z=np.empty_like(p,dtype='B')
    assert u.shape==p.shape[:2] and p.dtype==np.float64 and u.dtype==np.uint8
    def work(k):
        m=min(4,len(p)-k)
        ret=lib.grid_spikes(m*p.shape[1],p.shape[2],p[k].ctypes.data,u[k].ctypes.data,z[k].ctypes.data)
        if ret:raise ValueError(ret)
    list(pool.map(work,range(0,len(p),4)))
    return z.transpose(0,2,1)
def dyadics(a):
    Q=2**48
    x=a['W'][:,None,:]*a['q'].T[:,:,None]
    assert np.max(abs(x))<2
    g=np.rint(Q*x).astype('int64')
    b=np.array([round(Q*Rat(float(v))*sum(Rat(float(u)) for u in q)) for v,q in zip(a['bias'],a['q'].T)],'int64')
    for j in range(len(b)):
        assert 2*(sum(map(int,abs(g[j]).sum(0)))+abs(int(b[j])))<2**63
    return g,b,Q
def test_grid():
    rng=np.random.default_rng(421)
    p=rng.random((2,100,30))
    p[:,:4,0]=[.5,2**-100,.5,0]
    p[:,:,1]=1
    u=rng.integers(0,256,size=(2,30),dtype='B')
    u[:,0]=[0,128]
    z=replay_grid(p,u)
    for j in range(len(p)):
        for k in range(p.shape[2]):
            y=Rat(int(u[j,k]),256);old=0
            for t in range(p.shape[1]):
                y+=Rat(float(p[j,t,k]))
                assert z[j,t,k]==int(y)-old
                old=int(y)
@torch.no_grad()
def replay(name,args):
    root=ROOT/args.folder/name
    t=time.perf_counter()
    net,x,a,h=inputs(name,args.device)
    g,b,Q=dyadics(a)
    cand=dict(np.load(root/'candidates.npz'))
    N=len(cand['ids'])
    assert np.array_equal(cand['ids'],a['ids'][:N])
    assert np.array_equal(cand['v8bad'],h['adverse'][:N])
    grid=cand['grid_change_by_step'][:,-1]
    idx=np.flatnonzero(grid)
    assert np.array_equal(cand['new'],grid&~cand['v8bad'])
    props=cand['initial_numerators']
    scores=cand['logits']
    change=scores.argmax(1)
    winner=h['winner'][:N]
    assert np.array_equal(grid,change!=winner)
    margin=np.full(N,np.nan)
    maxerr=0.
    for off in range(0,len(idx),args.batch):
        ii=idx[off:off+args.batch]
        data=torch.as_tensor(x[a['ids'][ii]],dtype=torch.double,device=args.device)
        for k,blk in enumerate(net.blocks):
            p=block(data,blk)
            z=replay_grid(p.cpu().numpy(),props[ii,k])
            data=torch.as_tensor(z,dtype=torch.double,device=args.device)
        pred=net.scores(data).cpu().numpy()
        assert np.array_equal(change[ii],pred.argmax(1))
        err=np.max(abs(pred-scores[ii]));maxerr=max(maxerr,float(err))
        assert err<1e-10,(name,err)
        # Compute integer margins using the CPU binary trains; bound product quantization as D25.
        for t0,row in enumerate(ii):
            w,r=winner[row],change[row]
            margin[row]=(int((z[t0]*(g[w]-g[r])).sum())+int(b[w])-int(b[r]))/Q
        if (off//args.batch)%10==0 or off+args.batch>=len(idx):
            print(name,off+len(ii),len(idx),round(time.perf_counter()-t,1),flush=True)
    guard=2*(g.shape[1]*g.shape[2]+1)/Q
    assert np.all(margin[idx]<-guard)
    assert np.max(abs(margin[idx]-(scores[idx,winner[idx]]-scores[idx,change[idx]])))<=guard
    res=dict(model=name,grid_witnesses=len(idx),new=int(cand['new'].sum()),
             max_grid_margin=float(margin[idx].max()),radius=guard,
             sha256=digest(root/'candidates.npz'),max_score_error=maxerr,device=args.device,
             time_s=time.perf_counter()-t)
    np.savez(root/'replay.npz',margin=margin,ids=cand['ids'],grid=grid)
    (root/'replay.json').write_text(json.dumps(res,indent=2))
    print(res,flush=True)
if __name__=='__main__':
    args=cfg()
    with ThreadPoolExecutor(max_workers=2) as pool:
        test_grid()
        for name in args.models:replay(name,args)
