"""D33 stage 2. Full finite real-predecessor grid; source stage 1 is imported read-only."""
import torch,numpy as np,sys,time,json
from pathlib import Path
from d33_a100 import root,load,read,integer_weights,lif,scores
D=1<<50
modes=('raw','fraction','clip','half')
def transform(v,mode):
    cap=1-2**-24
    if mode=='fraction':
        return torch.remainder(v.double(),1).float().clamp_(max=cap)
    if mode=='clip':return v.clamp(0,cap)
    if mode=='raw':return v
    if mode=='half':return v*0.5
    if mode=='reset':return torch.zeros_like(v)
    raise ValueError(mode)
def threshold(p):
    # In every path interval [L,U), L is the threshold at which the path starts.
    # Minimizing feasible L over paths with >=k spikes locates each transition.
    a=p.double()*D
    b=a.long()
    assert torch.equal(b.double(),a) and p.abs().max()<100
    t=[];s=0
    for i in range(4):
        s=s+b[:,i]*(2<<i)
        t.append(D*(2<<i)-s)
    big=1<<62
    l=torch.full((5,len(p),2048),big,dtype=torch.int64,device=p.device)
    h=torch.full_like(l,-big)
    for word in range(16):
        lo=torch.full_like(t[0],-big)
        hi=-lo
        for j in range(4):
            x=t[j]+(word%(1<<j))*2*D
            if word>>j&1:lo=torch.maximum(lo,x)
            else:hi=torch.minimum(hi,x)
        n=bin(word).count('1')
        ok=lo<hi
        l[n]=torch.where(ok&(lo<l[n]),lo,l[n])
        h[n]=torch.where(ok&(hi>h[n]),hi,h[n])
    for i in range(1,5):h[i]=torch.maximum(h[i],h[i-1])
    for i in range(3,-1,-1):l[i]=torch.minimum(l[i],l[i+1])
    assert torch.equal(l[1:],h[:-1])
    return l[1:].transpose(0,1).contiguous()
def pairmetrics(y,r,cls):
    z=cls!=r[:,None]
    prev=r==y
    curr=cls==y[:,None]
    return dict(total=int(cls.size),changed=int(z.sum()),correct=int(curr.sum()),
        lost=int((prev[:,None]&~curr).sum()),gained=int((~prev[:,None]&curr).sum()),
        wrong_wrong=int((~prev[:,None]&~curr&z).sum()),targets_changed=int(z.any(1).sum()))
def grid(T,U,R,reference,opt,B):
    # Fixed-point dot products are exact in FP64 (largest absolute row sum times
    # 16 < 2^51). Class margins further include the +/-8192/Q rounding guard.
    assert np.abs(R).sum(1).max()*16<2**51
    A=torch.from_numpy(R.T.copy()).cuda().double()
    ref=torch.tensor(reference,dtype=torch.long,device='cuda')
    V=torch.floor(U.double()*D).long().contiguous()
    assert torch.isfinite(U).all() and U.abs().max()<1000
    bounded=opt in ('clip','fraction')
    if bounded:
        assert V.min()>=0 and V.max()<D
        a=(T<=0).sum(1,dtype=torch.uint8)
        b=(T<D).sum(1,dtype=torch.uint8)
        assert (b-a).max()<=1
        cut=torch.where(T>0,T,D).amin(1)
    ns=len(T)
    choice=torch.empty((ns,len(U)),dtype=torch.uint8,device='cuda')
    worst=torch.empty((ns,),dtype=torch.long,device='cuda')
    minimum=torch.empty((ns,),dtype=torch.float64,device='cuda')
    near=torch.empty_like(choice,dtype=torch.bool)
    start=time.perf_counter()
    for i in range(0,ns,B):
        ix=slice(i,i+B)
        if bounded:
            c=a[ix,None,:]+(V[None]>=cut[ix,None,:])
        else:
            c=(V[None]>=T[ix,0,None,:]).byte()
            for k in (1,2,3):c.add_(V[None]>=T[ix,k,None,:])
        # Map each 2 x 2 patch to the count needed for the linear head.
        n=c.view(c.shape[0],len(V),512,4).sum(3,dtype=torch.int32)
        logits=n.double()@A
        top=torch.topk(logits,2,dim=2)
        near[ix]=top.values[:,:,0]-top.values[:,:,1]<=8192.
        choice[ix]=top.indices[:,:,0].byte()
        repeated=ref[ix,None,None].expand(-1,len(V),1)
        base=logits.gather(2,repeated)
        logits.scatter_(2,repeated,-float('inf'))
        gap=base.squeeze(-1)-logits.max(2).values
        minimum[ix],worst[ix]=gap.min(1)
        if i==0 or i%(B*max(1,1000//B))==0:
            torch.cuda.synchronize()
            elapsed=time.perf_counter()-start
            print(opt,i+B,round(elapsed,3),flush=True)
            if i>0:assert elapsed*ns/(i+B)<2100,'pilot projected above 35 min per condition'
    return choice.cpu().numpy(),worst.cpu().numpy(),minimum.cpu().numpy(),near.cpu().numpy()
def replay(p,u,w):
    logits=[]
    for i in range(0,len(u),50):
        s=slice(i,i+50)
        z,v=lif(p[s].transpose(0,1).reshape(4,-1,512,2,2),u[s].reshape(-1,512,2,2))
        logits.append(scores(z,*w))
    return torch.cat(logits).cpu().numpy()
def run(prefix,local=False,pilot=False):
    out=root/('grid_pc' if local else 'grid_a100')
    if not pilot:out.mkdir(exist_ok=True)
    start=time.perf_counter()
    tf=prefix=='tf'
    torch.backends.cudnn.allow_tf32=tf
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    if local:
        z=np.load(root/prefix/'reset.npz')
        w=[torch.from_numpy(z[k]).cuda() for k in ('ee','ie','ei')]
        y=z['label'];reset=z['logits']
        certified=np.load(root/prefix/'ideal.npz')['guaranteed']
        file=lambda k:root/prefix/(k+'.npy')
    else:
        z=np.load(root/'replica'/(prefix+'.npz'))
        y=z['y'];reset=z['reset']
        weight=load(read('vgg.safetensors'))
        w=[weight[k].clamp_min(0).cuda() for k in ('layers.38.weight_ee','layers.38.weight_ie','layers.39.weight_ei')]
        certified=z['margins'].min(1)>8192
        file=lambda k:root/(prefix+'_'+k+'.npy')
    R,Q=integer_weights(*[v.cpu().numpy() for v in w])
    order=np.random.default_rng(97000).permutation(10000)
    pred=order[:5000];targets=order[5000:]
    if pilot:targets=targets[:100]
    r=reset[targets].argmax(1)
    y0=y[targets]
    certified=certified[targets]
    p=torch.from_numpy(np.load(file('cur'),mmap_mode='r')[targets]).cuda()
    v=torch.from_numpy(np.load(file('v'),mmap_mode='r')[pred]).cuda()
    s=np.stack([np.random.default_rng(k).permutation(5000)[:len(r)] for k in [97001,97002,97003]],axis=1)
    reset2=replay(p,torch.zeros((len(targets),2048),device='cuda'),w)
    assert np.array_equal(reset2,reset[targets])
    T=torch.cat([threshold(chunk) for chunk in p.split(100)])
    if local:
        assert np.array_equal(T.cpu().numpy(),np.load(file('thresholds'),mmap_mode='r')[targets])
    ans=dict(prefix=prefix,targets=len(r),pred=len(pred),certified=int(certified.sum()),reset_correct=int((r==y0).sum()),modes={})
    J=np.arange(len(r))
    B=12 if local else 40
    for opt in modes:
        V=transform(v,opt)
        outside=(V<0)|(V>=1)
        cls,worst,gaps,near=grid(T,V,R,r,opt,B)
        disagree=cls!=r[:,None]
        pos=disagree.any(1)
        paired=cls[J[:,None],s]
        replays=np.stack([replay(p,V[ix],w) for ix in [*s.T,worst]],axis=1)
        yhat=replays.argmax(-1)
        change=pairmetrics(y0,r,cls)
        change.update(near=int(near.sum()),paired=pairmetrics(y0,r,paired),paired_fp=pairmetrics(y0,r,yhat[:,:3]),
            fp_changed=int(((yhat[:,3]!=r)&pos).sum()),fp_disagree_class=int(((yhat[:,3]!=cls[J,worst])&pos).sum()),
            certified_ideal_changed=int((pos&certified).sum()),certified_fp_selected_changed=int((certified&(yhat[:,3]!=r)).sum()),
            paired_fp_ideal_diff=int((paired!=yhat[:,:3]).sum()),outside=int(outside.sum()),outside_images=int(outside.any(1).sum()),
            seconds_total=round(time.perf_counter()-start,3))
        if not pilot:
            f=out/(prefix+'_'+opt+'.npz')
            assert not f.exists()
            np.savez_compressed(f,targets=targets,predecessors=pred,ref=r,labels=y0,certified=certified,assign=s,classes=cls,
                most_adverse=worst,margin=gaps/(16*Q),ambiguous=np.argwhere(near),replays=replays)
        print(prefix,opt,json.dumps(change),flush=True)
        ans['modes'][opt]=change
    if not pilot:(out/(prefix+'.json')).write_text(json.dumps(ans,indent=2))
if __name__=='__main__':
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    local='local' in sys.argv
    for k in (['tf'] if 'tf' in sys.argv else (['fp'] if 'fp' in sys.argv else ['tf','fp'])):
        run(k,local,'pilot' in sys.argv)
