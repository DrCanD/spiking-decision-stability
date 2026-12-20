"""D25 extension. Frozen binary64 network. Targeted discovery only, with exact independent replay elsewhere."""
from pathlib import Path
import os, sys, json, time, argparse
for env in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[env]='1'
sys.dont_write_bytecode=True
import numpy as np, torch, torch.nn.functional as F
ROOT=Path(__file__).resolve().parent
D25=ROOT.parent.parent/'03_Deneyler'/'D25'
sys.path.insert(0,str(D25))
import forward as v8
from forward import digest
torch.set_num_threads(1)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
def inputs(name,device):
    old=D25/name;meta=json.loads((old/'forward.json').read_text())
    assert meta['model']==name
    if name.endswith('_71001'):
        state=v8.E.load()
    else:
        ck=v8.D11/'agirliklar'/meta['checkpoint']
        assert digest(ck)==meta['ck_sha']
        state=torch.load(ck,map_location='cpu',weights_only=True)['state']
    net=v8.Net(state,meta['L'],meta['beta'],meta['zb'],device)
    test=v8.D11/(name[:3].lower()+'100_test.npy')
    assert meta['x_sha']==digest(test) and meta['readout_sha']==digest(old/'readout.npz')
    a=dict(np.load(old/'readout.npz')); phase=dict(np.load(old/'phase.npz'))
    assert np.array_equal(phase['ids'],a['ids']) and not phase['uncertain'].any()
    integer=np.load(old/'integer.npz')
    assert np.array_equal(phase['adverse'],integer['minimal'] < -integer['radius'])
    assert np.array_equal(phase['sharp'],integer['minimal'] > integer['radius'])
    assert np.array_equal(phase['winner'],a['mf'].argmax(1))
    assert np.array_equal(net.W.cpu().numpy(),a['W'])
    assert np.max(abs(net.q.cpu().numpy()-a['q']))<1e-12
    net.q=torch.as_tensor(a['q'],device=device)
    return net, np.load(test,mmap_mode='r'), a, phase
def block(x,blk):
    W,b,K,m,s,o=blk
    y=F.linear(x,W,b)
    y=torch.bmm(K,y.permute(2,1,0).contiguous())
    return ((y.permute(2,1,0).contiguous()-m)*s+o).sigmoid()
def spikes(P,u):
    y=P+u[:,None,:].double()/256
    c=y.floor()
    z=torch.diff(c,dim=1,prepend=torch.zeros_like(c[:,:1]))
    gap=(y-y.round()).abs().amin((1,2))
    return z,gap
def row_choice(P,g):
    # Prefix increments e_t = floor(P_t+u) - floor(P_t).
    # Their contribution to the row objective is sum_t (g_t-g_{t+1}) e_t.
    # Search all 255 positive numerators, excluding 0 to avoid near-zero prefix ambiguities.
    q=(P.frac()*256).floor().long()
    threshold=(256-q).clamp_min(1)
    d=-torch.diff(g,dim=1,append=torch.zeros_like(g[:,:1]))
    updates=torch.zeros((P.size(0),257,P.size(2)),dtype=P.dtype,device=P.device)
    updates.scatter_add_(1,threshold,d)
    val=updates[:,1:256].cumsum(1)
    # Prefer a central numerator if its objective is optimal.
    index=val.argmin(1)
    return torch.where(val[:,127]<=val.gather(1,index[:,None]).squeeze(1),127,index).add(1).byte()
def simulation(net,x,start,grads=None):
    z=x; result=[];gaps=[];binary=[]
    for k,blk in enumerate(net.blocks):
        P=block(z,blk).cumsum(1)
        u=start[:,k] if grads is None else row_choice(P,grads[k])
        z,gap=spikes(P,u)
        gaps.append(gap);binary.append((z.eq(1)|z.eq(0)).all((1,2)))
        result.append(u)
    return net.scores(z),torch.stack(result,1),torch.stack(gaps,1),torch.stack(binary,1).all(1)
def sensitivity(net,x,start,w,r):
    # Surrogate used only to propose phases. Hard network for all decisions.
    with torch.enable_grad():
        z=x;xs=[]
        for k,blk in enumerate(net.blocks):
            p=block(z,blk)
            actual,_=spikes(p.detach().cumsum(1),start[:,k])
            z=(p-p.detach()+actual).requires_grad_(True)
            xs.append(z)
        scores=net.scores(z)
        idx=torch.arange(len(x),device=x.device)
        return torch.autograd.grad((scores[idx,w]-scores[idx,r]).sum(),xs)
def score_guards(a):
    G=a['W'].T[:,None,:]*a['q'][None,:,:]
    b=a['q'].sum(0)*a['bias']
    return 8*np.finfo('d').eps*(G.shape[0]*G.shape[1]+sum(G.shape)+16)*(1+np.max(abs(G).sum((0,1))+abs(b)))
def select_winners(scores,w):
    s=scores.clone()
    s.scatter_(1,w[:,None],-torch.inf)
    val,r=s.max(1)
    return scores.gather(1,w[:,None]).squeeze(1)-val,r
def cfg():
    p=argparse.ArgumentParser()
    p.add_argument('models',nargs='+');p.add_argument('--device',default='cuda')
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--limit',type=int,default=0);p.add_argument('--passes',type=int,default=2)
    p.add_argument('--folder',required=True)
    return p.parse_args()
@torch.no_grad()
def run(name,args):
    t0=time.perf_counter()
    out=ROOT/args.folder/name
    out.mkdir(exist_ok=False,parents=True)
    dev=args.device
    net,x,a,h=inputs(name,dev)
    ref=np.load(D25/name/'p_last.npy',mmap_mode='r')
    N,T,H=ref.shape;L=len(net.blocks);guard=score_guards(a)
    if args.limit:N=min(N,args.limit)
    center=a['rounded'].argmax(1)[:N]
    w=h['winner'][:N];v8bad=h['adverse'][:N]
    best=np.full((N,L,H),128,dtype=np.uint8);gap=np.zeros((N,L))
    pred=np.zeros_like(a['rounded'][:N]);first=np.zeros(N,dtype=np.int8)
    delta=[0.,0.,0.]
    won=np.zeros((N,args.passes),bool)
    for j in range(0,N,args.batch):
        sl=slice(j,min(N,j+args.batch)); ids=a['ids'][sl]
        data=torch.as_tensor(x[ids],device=dev,dtype=torch.double)
        p,mf,_,rd,_,_=net.run(data)
        for k,(v,s) in enumerate(((p,ref[sl]),(mf,a['mf'][sl]),(rd,a['rounded'][sl]))):
            err=float(np.max(abs(v.cpu().numpy()-s)))
            delta[k]=max(delta[k],err)
            assert err<1e-11,(k,err)
        assert np.array_equal(rd.argmax(1).cpu().numpy(),center[sl])
        current=torch.as_tensor(best[sl],device=dev)
        wt=torch.as_tensor(w[sl],device=dev)
        rival=torch.as_tensor(h['rival'][sl],device=dev)
        best_value,_=select_winners(rd,wt)
        prior=rd
        u_best=current; gaps=torch.zeros((len(ids),L),dtype=rd.dtype,device=dev)
        for step in range(args.passes):
            grads=sensitivity(net,data,current,wt,rival)
            scores,uc,g,binary=simulation(net,data,current,grads)
            m,r=select_winners(scores,wt)
            assert binary.all()
            eligible=(g.amin(1)>1e-10)
            better=(m<best_value)&eligible
            u_best=torch.where(better[:,None,None],uc,u_best)
            prior=torch.where(better[:,None],scores,prior)
            gaps=torch.where(better[:,None],g,gaps)
            best_value=torch.minimum(best_value,torch.where(eligible,m,torch.inf))
            won[sl,step]=(best_value < -guard).cpu().numpy()
            current=uc
            rival=r
        best[sl]=u_best.cpu().numpy()
        pred[sl]=prior.cpu().numpy();gap[sl]=gaps.cpu().numpy()
        if (j//args.batch)%8==0 or sl.stop==N:
            print(name,sl.stop,N,'new',np.sum(won[:sl.stop,-1] & ~v8bad[:sl.stop]),
                  'elapsed',round(time.perf_counter()-t0,1),flush=True)
    new=won[:,-1]&~v8bad
    assert (best[new,:-1]!=128).any((1,2)).all()
    assert (gap[new]>1e-10).all() and np.array_equal(won[:,-1],pred.argmax(1)!=w)
    summary=dict(name=name,N=N,old=int(v8bad.sum()),new=int(new.sum()),all_witness=int((v8bad|new).sum()),
                 new_by_step=[int((m&~v8bad).sum()) for m in won.T], max_abs_errors_p_mf_rounded=delta,
                 guard=guard,elapsed=time.perf_counter()-t0,torch=str(torch.__version__),
                 device=torch.cuda.get_device_name(0) if dev=='cuda' else dev)
    np.savez(out/'candidates.npz',ids=a['ids'][:N],v8bad=v8bad,new=new,
             initial_numerators=best,logits=pred,prefix_gaps=gap,grid_change_by_step=won)
    (out/'search.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
if __name__=='__main__':
    args=cfg()
    for name in args.models:run(name,args)
