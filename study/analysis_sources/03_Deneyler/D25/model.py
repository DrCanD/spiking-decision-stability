"""Frozen numerical forward operator for D25. Does not train a model.
Inputs are pre-binned counts, network checkpoint, and local array of row indices.
The article's frozen SHD replay does not require this step.
"""
import numpy as np,torch,torch.nn.functional as F
from pathlib import Path
import sys,argparse
T=100
F64=torch.float64
def real_impulse(w, prefix):
    # The input is constant over each unit interval. The first impulse
    # coefficient includes that interval's integrated input contribution.
    lam = -w[prefix+"raw_lam"].exp()
    lag = torch.arange(T, device=lam.device, dtype=F64)
    channel = w[prefix+"mix"] * torch.expm1(lam) / lam
    return (channel[..., None] * torch.exp(lam[..., None] * lag)).sum(1)

def spikes(p, audit=False):
    # Form exactly the half-up rule used in the reference network.
    s = torch.cumsum(p, dim=1)
    c = torch.floor(s + .5)
    z = torch.diff(c, dim=1, prepend=torch.zeros_like(c[:, :1]))
    if not audit:
        return z
    gap = ((s - s.floor()) - .5).abs().amin((1,2))
    return z, gap, ((z != 0) & (z != 1)).any((1,2))

def impulse(w,k,zb):
    if k+'raw_lam' in w:return real_impulse(w,k)
    if k+'r_raw' in w:
        a=torch.polar(w[k+'r_raw'].sigmoid(),w[k+'theta_p'])
        mix=torch.complex(w[k+'mix_re'],w[k+'mix_im'])
    else:
        a=w[k+'a_raw'].sigmoid()
        mix=w[k+'mix']
    lag=torch.arange(100,dtype=torch.double,device=a.device)
    return ((mix*(1-a) if zb else mix)[...,None]*torch.exp(a.log()[...,None]*lag)).sum(1).real

class Net:
    def __init__(self,state,L,beta,zb,device):
        w={k:v.to(device=device,dtype=torch.double) for k,v in state.items()}
        self.blocks=[]
        t=torch.arange(100,device=device)
        lag=t[:,None]-t[None,:]
        for n in range(L):
            k=f'layers.{n}.'
            g=impulse(w,k+'dend.',zb)
            K=(g[:,lag.clamp_min(0)]*(lag>=0)).contiguous()
            scale=beta*w[k+'norm.weight']/(w[k+'norm.running_var']+1e-5).sqrt()
            offset=beta*(w[k+'norm.bias']-w[k+'theta'])
            self.blocks.append((w[k+'proj.weight'],w[k+'proj.bias'],K,w[k+'norm.running_mean'],scale,offset))
        self.W=w['readout.weight'];self.bias=w['readout.bias']
        self.q=impulse(w,'ro.',zb).cumsum(1).flip(1).T.contiguous()/100
    def scores(self,x):return (F.linear(x,self.W,self.bias)*self.q).sum(1)
    def run(self,x):
        a=b=x; gap=torch.tensor(1.,device=x.device,dtype=torch.double)
        for l,(W,bias,K,mu,scale,offset) in enumerate(self.blocks):
            def op(y):
                m=F.linear(y,W,bias)
                out=torch.bmm(K,m.permute(2,1,0).contiguous())
                return ((out.permute(2,1,0).contiguous()-mu)*scale+offset).sigmoid()
            a=op(a)
            p=a if l==0 else op(b)
            b,near,err=spikes(p,True)
            if err.any():raise ValueError('non-binary')
            if l+1<len(self.blocks):gap=torch.minimum(gap,near.min())
        return p,self.scores(a),self.scores(p),self.scores(b),gap,near.min()


@torch.no_grad()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("checkpoint",type=Path)
    parser.add_argument("counts",type=Path)
    parser.add_argument("index",type=Path,help="npz with ids, labels, speaker, held, original_mf, original_rounded in selected row order")
    parser.add_argument("output",type=Path)
    parser.add_argument("--beta",type=float,required=True,choices=[5.,8.,12.])
    parser.add_argument("--device",choices=["cpu","cuda"],default="cuda")
    args=parser.parse_args()
    import hashlib,json
    def digest(path):
        with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
    state=torch.load(args.checkpoint,map_location="cpu",weights_only=True)
    cfg=state["cfg"]
    assert cfg["norm_type"]=="batchnorm" and cfg["readout_pool"]=="mean" and cfg["dt_factor"]==1
    net=Net(state['state'],cfg['n_layers'],args.beta,cfg["zoh_b"],args.device)
    out=args.output;out.mkdir(exist_ok=False)
    x=np.load(args.counts,mmap_mode='r')
    idx=np.load(args.index)
    cols={k:idx[k] for k in ("ids","labels","speaker","held","original_mf","original_rounded")}
    n=len(cols["ids"]); H=cfg["n_hidden"]
    store=np.lib.format.open_memmap(out/"p_last.npy",mode="w+",shape=(n,T,H),dtype="d")
    scores=[[],[],[]]
    for s in range(0,n,32):
        ids=cols["ids"][s:s+32]
        p,mf,mixed,rd,_,_=net.run(torch.as_tensor(x[ids],dtype=torch.float64,device=args.device))
        store[s:s+len(ids)]=p.cpu().numpy()
        for parts,u in zip(scores,[mf,mixed,rd]):parts.append(u.cpu().numpy())
    store.flush()
    for k,parts in zip(["mf","mixed","rounded"],scores):cols[k]=np.concatenate(parts)
    np.savez(out/"readout.npz",**cols,W=net.W.cpu().numpy(),bias=net.bias.cpu().numpy(),q=net.q.cpu().numpy())
    (out/"forward.json").write_text(json.dumps(dict(p_sha=digest(out/"p_last.npy"),readout_sha=digest(out/"readout.npz")),indent=2))

if __name__=="__main__":main()
