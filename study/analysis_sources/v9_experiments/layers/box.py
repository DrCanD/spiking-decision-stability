"""Conservative prefix boxes. Stop at the first failed rival. No positives accepted without extra audit."""
from search import *
def sig_lower(x):
    # exp(x) >= max(1+x/1024,0)^1024. Clipping x above to 32 only loosens a lower bound.
    y=x.clamp(-1024.,32.).div(1024.).add(1.)
    for _ in range(10):y.square_()
    return (y/(1+y)-1e-9).clamp_min_(0.)
def counts(l,u,t):
    lower=(l.cumsum(1)-1e-8).floor_().clamp_min_(0.)
    upper=torch.minimum((u.cumsum(1)+1e-8).ceil_(),t)
    assert torch.all(lower<=upper)
    return lower,upper
def prep(blk):
    W,b,K,m,s,o=blk
    D=-torch.diff(K,dim=2,append=torch.zeros_like(K[:,:,:1]))
    shift=((K.sum(2)*b[:,None]-m[:,None])*s[:,None]+o[:,None]).T
    D=(D*s[:,None,None]).contiguous()
    # Relative padding on a bound for absolute mass before summing, including signed cancellation.
    mass=K.abs().sum(2)*(2*100*W.abs().sum(1)[:,None]+b.abs()[:,None])+m.abs()[:,None]
    pad=1e-8*(1+(mass*s.abs()[:,None]+o.abs()[:,None]).T)
    return W,D,shift,pad
def stride(X,W,D):
    X=F.linear(X,W)
    return torch.bmm(D,X.permute(2,1,0).contiguous()).permute(2,1,0).contiguous()
def propagate(net,blocks,data):
    T=data.shape[1]
    t=torch.arange(1,T+1,device=data.device,dtype=data.dtype)[None,:,None]
    # Probabilities of the first hidden layer fixed by the input.
    p=block(data,net.blocks[0])
    low,high=counts(p,p,t)
    widths=[(high-low).mean((1,2))]
    for W,D,shift,pad in blocks:
        c=stride((high+low)*.5,W,D)+shift
        r=stride((high-low)*.5,W.abs(),D.abs())+pad
        low,high=counts(sig_lower(c-r),1-sig_lower(-c-r),t)
        widths.append((high-low).mean((1,2)))
    return low,high,torch.stack(widths,1)
def rival_lower(net,low,high,w,r):
    q=net.q;W=net.W;b=net.bias
    G=q[:,w].T[:,:,None]*W[w,None,:]-q[:,r].T[:,:,None]*W[r,None,:]
    D=-torch.diff(G,dim=1,append=torch.zeros_like(G[:,:1]))
    shift=(q[:,w]*b[w]-q[:,r]*b[r]).sum(0)
    mass=2*100*((q[:,w].abs().sum(0)*W[w].abs().sum(1))+(q[:,r].abs().sum(0)*W[r].abs().sum(1)))
    pad=1e-7*(1+mass+q[:,w].abs().sum(0)*b[w].abs()+q[:,r].abs().sum(0)*b[r].abs())
    return shift+(D*torch.where(D>=0,low,high)).sum((1,2))-pad
@torch.no_grad()
def run(name,args):
    out=ROOT/args.folder/name
    t0=time.perf_counter()
    net,x,a,h=inputs(name,args.device)
    blocks=[prep(blk) for blk in net.blocks[1:]]
    n=len(a['ids'])
    widths=[]; failed=[]
    if args.limit:n=min(n,args.limit)
    for off in range(0,n,args.batch):
        idx=slice(off,min(n,off+args.batch))
        data=torch.as_tensor(x[a['ids'][idx]],dtype=torch.double,device=args.device)
        low,high,width=propagate(net,blocks,data)
        w=torch.as_tensor(h['winner'][idx],device=args.device)
        r=torch.as_tensor(h['rival'][idx],device=args.device)
        v=rival_lower(net,low,high,w,r)
        # Failure even against one rival suffices. Refuse to report a positive on this numerical pass.
        assert torch.isfinite(v).all() and torch.all(v<=0),('extra positive audit required',name,idx,float(v.max()))
        failed.append(v.cpu().numpy());widths.append(width.cpu().numpy())
        if (off//args.batch)%20==0 or idx.stop==n:
            print(name,idx.stop,n,round(time.perf_counter()-t0,1),flush=True)
    failed=np.concatenate(failed);widths=np.concatenate(widths)
    report=dict(name=name,n=n,positive=0,max_failed_rival_lower=float(failed.max()),
                mean_count_interval_width=widths.mean(0).tolist(),time_s=time.perf_counter()-t0)
    prefix='box' if not args.limit else 'box_smoke'
    np.savez(out/(prefix+'.npz'),ids=a['ids'][:n],rival=h['rival'][:n],lower=failed,widths=widths)
    (out/(prefix+'.json')).write_text(json.dumps(report,indent=2))
    print(report,flush=True)
if __name__=='__main__':
    args=cfg()
    for name in args.models:run(name,args)
