"""Exploratory second search restricted to the two SSC cases unresolved by the fixed two passes."""
from search import *
import replay as R
from concurrent.futures import ThreadPoolExecutor
@torch.no_grad()
def run(name):
    out=ROOT/'targeted'/name
    t0=time.perf_counter()
    net,x,a,h=inputs(name,'cpu')
    primary=dict(np.load(out/'replay.npz'))
    rows=np.flatnonzero(~primary['grid']&h['sharp'])
    assert rows.size==1
    row=int(rows[0]);idx=int(a['ids'][row])
    w=int(h['winner'][row])
    case=torch.as_tensor(x[[idx]],dtype=torch.double)
    p,mf,_,rd,_,_=net.run(case)
    assert np.max(abs(mf.numpy()[0]-a['mf'][row]))<1e-10
    assert np.max(abs(rd.numpy()[0]-a['rounded'][row]))<1e-10
    assert np.max(abs(p.numpy()[0]-np.load(D25/name/'p_last.npy',mmap_mode='r')[row]))<1e-10
    d=len(net.blocks);H=p.shape[-1]
    g,b,Q=R.dyadics(a)
    # Two starting conditions per target: centred and a fixed pseudo-random start.
    # The shortlist includes the three next-lowest margins from D25.
    order=np.argsort(h['min_by_rival'][row])[:4]
    rng=np.random.default_rng(92605)
    assert w not in order and order[0]==h['rival'][row]
    us=np.full((8,d,H),128,dtype='B')
    us[1::2]=rng.integers(1,256,size=(4,d,H),dtype='B')
    target=torch.as_tensor(np.repeat(order,2))
    data=case.expand(8,-1,-1).contiguous()
    winner=torch.full((8,),w,dtype=torch.long)
    uu=torch.as_tensor(us)
    trials=[]
    for step in range(2):
        gg=sensitivity(net,data,uu,winner,target)
        scores,uu,gaps,ok=simulation(net,data,uu,gg)
        m,comp=select_winners(scores,winner)
        assert ok.all()
        for k in range(8):
            if k==0 and step==0:continue
            trials.append(dict(step=step,initial_rival=int(order[k//2]),target=int(target[k]),random=bool(k%2),
                               margin=float(m[k]),gap=float(gaps[k].min())))
            if m[k] >= -score_guards(a) or gaps[k].min()<=1e-10:continue
            saved=uu[k:k+1].numpy().copy()
            z=case
            for ell,blk in enumerate(net.blocks):
                y=R.replay_grid(block(z,blk).numpy(),saved[:,ell])
                z=torch.as_tensor(y,dtype=torch.double)
            rep=net.scores(z).numpy()[0]
            assert np.max(abs(rep-scores[k].numpy()))<1e-10
            r=int(rep.argmax())
            margin=(int((y[0]*(g[w]-g[r])).sum())+int(b[w])-int(b[r]))/Q
            radius=2*(g.shape[1]*g.shape[2]+1)/Q
            assert r!=w and margin<-radius and abs((rep[w]-rep[r])-margin)<radius
            dest=out/'secondary_witness.npz'
            np.savez(dest,id=idx,row=row,w=w,r=r,u8=saved[0],logits=rep,margin=margin,
                     trial=k,step=step,radius=radius)
            report=dict(model=name,id=idx,row=row,found=True,margin=margin,unresolved_after=0,
                        seconds=time.perf_counter()-t0,initial_digest=digest(out/'candidates.npz'),
                        witness=digest(dest),trials=trials)
            (out/'secondary.json').write_text(json.dumps(report,indent=2))
            print(report,flush=True)
            return
        target=comp
    report=dict(model=name,id=idx,row=row,found=False,unresolved_after=1,
                seconds=time.perf_counter()-t0,trials=trials)
    (out/'secondary.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
if __name__=='__main__':
    with ThreadPoolExecutor(max_workers=1) as pool:
        R.pool=pool
        for name in ['SSC_123','SSC_999']:run(name)
