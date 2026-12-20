"""Integer enclosures for signed IF. Torch CPU and CUDA. No float summation in the bound."""
import torch
import torch.nn.functional as F
T=32;H=128;Q=1<<42;D=1<<51;R=T*H+1
def weights(fc,scale):
    w,b=fc
    gain=(w.double()*scale.reshape(1,-1).double()/4).repeat_interleave(4,dim=1)
    A=torch.round(gain*Q).long();B=torch.round(b.double()*T*Q).long()
    assert max(T*sum(abs(int(z)) for z in row)+abs(int(y)) for row,y in zip(A.cpu().tolist(),B.cpu().tolist()))<2**61
    return A,B
def counts(P,U):
    # P: b by 32 by 128, U: b by 128. Signed, unrestricted raw initial state.
    b=len(P)
    y=P.double()*D
    u=U.double()*D
    assert (y.abs()<8*D).all().item() and (u.abs()<512*D).all().item()
    fl=y.floor().long();oc=u.floor().long()
    # No signed 64-bit overflow: |prefix+offset| < (32*8+512)*D, thresholds <=32*D.
    nbad=(fl.double()!=y).sum().item(); offbad=(oc.double()!=u).sum().item()
    zero=torch.zeros_like(oc)
    endpoints=torch.stack((oc,zero,zero+D-1),dim=1)
    lower=torch.zeros_like(endpoints)
    prefix=fl.cumsum(1)
    for t in range(T):lower.add_(prefix[:,t,None,:]+endpoints >= (lower+1)*D)
    if nbad:
        # Round the signed currents up in a second run to cover non-grid values.
        # Even when u is off-grid, integer upper prefixes make floor(D*u) sufficient.
        prefix=y.ceil().long().cumsum(1);upper=torch.zeros_like(lower)
        for t in range(T):upper.add_(prefix[:,t,None,:]+endpoints >= (upper+1)*D)
        assert (lower<=upper).all()
    else:upper=lower
    assert (lower[:,1]<=lower[:,2]).all() and (lower[:,2]-lower[:,1]<=1).all()
    return lower,upper,nbad,offbad
def bounds(P,U,ref,AB,keep_counts=False):
    a,b=AB
    low,high,nbad,offbad=counts(P,U)
    w=ref.long()
    delta=a[w,None,:]-a[None,:,:];db=b[w,None]-b[None,:]
    neg=delta<0
    rows=torch.arange(len(P),device=P.device)
    skip=1<<62
    def minimize(lo,hi):
        v=(torch.where(neg,hi[:,None],lo[:,None])*delta).sum(2)+db
        v[rows,w]=skip
        return v.min(1)
    # lower, upper on minimum margin for the matching last state and the product set.
    ml,mi=minimize(low[:,0],high[:,0])
    hl,hi=minimize(low[:,1],high[:,2])
    if nbad:
        mu,mi=minimize(high[:,0],low[:,0])
        hu,hi=minimize(high[:,1],low[:,2])
        assert (mu>=ml).all() and (hu>=hl).all()
    else:mu,hu=ml,hl
    vals={'ml':ml,'mu':mu,'mr':mi.byte(),'hl':hl,'hu':hu,'hr':hi.byte()}
    if keep_counts:
        vals.update(m_lo=low[:,0].byte(),m_hi=high[:,0].byte(),h_lo=low[:,1].byte(),h_hi=high[:,2].byte())
    return vals,neg[rows,hi],nbad,offbad
def replay_tail(P,U,scale,fc):
    b=len(P)
    u=U.reshape(b,32,2,2)
    sc=None
    for i in range(T):
        u=u+P[:,i].reshape(b,32,2,2)
        z=(u>=1).float()
        u=u-z
        r=F.linear(F.avg_pool2d(z*scale,2).flatten(1),*fc)
        sc=r if i==0 else sc+r
    return sc
def representable(hi):
    return hi.float()*(1.-2.**-24)
