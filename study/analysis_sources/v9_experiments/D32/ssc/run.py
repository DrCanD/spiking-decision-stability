import os,sys
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[k]='1'
sys.dont_write_bytecode=True
assert __debug__
from exact import *
import argparse,torch
import torch.nn.functional as nn
torch.set_num_threads(1)
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32=False
def gpu(x):return torch.as_tensor(x,dtype=torch.double,device='cuda')
def cpu(x):return x.cpu().numpy()
def save(d,p):p.write_text(json.dumps(d,indent=2,default=lambda x:x.item()))
def chunks(n,b):
    return [slice(i,min(i+b,n)) for i in range(0,n,b)]
def op(x,b):
    W,bias,K,m,s,o=b
    y=nn.linear(x,W,bias)
    v=torch.bmm(K,y.permute(2,1,0).contiguous())
    return ((v.permute(2,1,0).contiguous()-m)*s+o).sigmoid()
def counts(p,u):
    v=p.cumsum(1)+u
    # For an ambiguous prefix, use the exact dyadic sum of the frozen binary64 inputs.
    z=v.floor()
    gap=(v-v.round()).abs()
    near=gap<1e-11
    if near.any():
        for i,t,h in cpu(near.nonzero()):
            b=.5 if not torch.is_tensor(u) else float(u[0 if u.size(0)==1 else i,0,h])
            f=F(b)+sum(F(float(x)) for x in cpu(p[i,:t+1,h]))
            z[i,t,h]=int(f)
    out=torch.diff(z,dim=1,prepend=torch.zeros_like(z[:,:1]))
    assert torch.logical_or(out==0,out==1).all()
    return out,v[:,-1].frac(),float(gap.amin()),int(near.sum())
class Model:
    def __init__(self,pack):
        self.layers=[]
        t=torch.arange(100,device='cuda')
        lag=t[:,None]-t
        for j in range(6):
            b=[gpu(pack[f'l{j}_{k}']) for k in range(6)]
            b[2]=(b[2][:,lag.clamp_min(0)]*(lag>=0)).contiguous()
            self.layers.append(b)
        self.w=gpu(pack['W']);self.b=gpu(pack['bias']);self.q=gpu(pack['q'])
        self.gap=1.;self.near=0
    def scores(self,z):return (nn.linear(z,self.w,self.b)*self.q).sum(1)
    def forward(self,p,u):
        history=[]
        for j,layer in enumerate(self.layers):
            if j:p=op(z,layer)
            z,rem,gap,n=counts(p,u[:,j:j+1] if torch.is_tensor(u) else u)
            self.gap=min(self.gap,gap)
            self.near+=n
            history.append(rem)
        return p,self.scores(z),torch.stack(history,1)
def direct_cpu(P,phase,a,direct):
    if not len(P):return 0.
    v=P.cumsum(1)+phase[:,None,:]
    c=np.floor(v)
    near=np.where(abs(v-np.rint(v))<1e-11)
    for i,t,h in zip(*near):
        c[i,t,h]=int(F(float(phase[i,h]))+sum(F(float(x)) for x in P[i,:t+1,h]))
    z=np.diff(c,axis=1,prepend=0)
    assert ((z==0)|(z==1)).all()
    replay=((z@a['W'].T+a['bias'])*a['q']).sum(1)
    assert np.array_equal(direct.argmax(1),replay.argmax(1))
    return float(abs(direct-replay).max())
def run(args,seed):
    out=R/args.target/f'SSC_{seed}'
    out.mkdir(exist_ok=False,parents=True)
    t0=time.perf_counter()
    panel=dict(np.load(checked(R/'panel.npz')))
    a=dict(np.load(checked(R/f'SSC_{seed}.npz')))
    assert np.array_equal(panel['test_id'],a['id'])
    n=args.n
    test=gpu(panel['test'][:n]);val=gpu(panel['val'])
    y=a['labels'][:n];ctr=a['rounded'][:n].argmax(1);mf=a['mf'][:n].argmax(1)
    net=Model(a)
    pool=Check(a,args.threads)
    bound=gpu(pool.variation)
    net.gap=1.
    v=net.forward(op(val,net.layers[0]),.5)[2]
    assert v.shape==(64,6,1024) and v.min()>=0 and v.max()<1
    first=op(test,net.layers[0])
    center=gpu(np.full((1,6,1024),.5))
    starts=torch.cat([center,v])
    np.save(out/'starts.npy',cpu(starts))
    A=args.contexts+1
    shape=(A,n)
    x={k:np.zeros(shape,'i1') for k in ('direct','verdict','path','rival','witness')}
    x.update(minimum=np.zeros(shape,'i8'),integer_replay=np.zeros(shape,'i8'),
             code=np.zeros((*shape,1024),'u1'),scores=np.zeros((*shape,35)),
             screen=np.zeros(shape))
    meta=dict(seed=seed,device=torch.cuda.get_device_name(0),torch=str(torch.__version__),
              n=n,contexts=A-1,threads=args.threads,batch=args.batch,
              protocol=sha(R/'PROTOCOL.md'),source={f:sha(R/f) for f in ['run.py','exact.py','frozen.json']},
              center_error=0.,direct_error=0.,exact_error=0.,guard=pool.guard,rad=pool.rad,
              all_control=0.,forward_s=0.,screen_s=0.,transfer_s=0.,exact_s=0.,direct_replay_s=0.,
              direct_replays=0,full_tests=0,control_tests=0)
    torch.cuda.synchronize()
    meta['setup']=time.perf_counter()-t0
    def verify(i,sl,prob,idx,match,screen,score,baseline):
        key=(i,idx+sl.start)
        answer=pool.exact(prob,x['direct'][key])
        if baseline:
            meta['control_tests']+=len(idx)
            meta['all_control']+=answer['sec']
            assert np.all(answer['answer'][screen[idx]]==1)
        else:
            meta['exact_s']+=answer['sec']
            meta['full_tests']+=len(idx)
        meta['exact_error']=max(meta['exact_error'],answer['error'])
        use=match[idx]&~screen[idx]
        loc=(i,idx[use]+sl.start)
        for k,vk in [('minimum','minimum'),('integer_replay','margin'),('rival','rival'),
                     ('witness','winner'),('code','code'),('verdict','answer')]:
            x[k][loc]=answer[vk][use]
    with ThreadPoolExecutor(max_workers=1) as bg:
        queue=[]
        for i in range(A):
            for sl in chunks(n,args.batch):
                t=time.perf_counter()
                p,score,_=net.forward(first[sl],starts[i:i+1])
                logits=cpu(score)
                meta['forward_s']+=time.perf_counter()-t
                if i==0:
                    err=float(abs(logits-a['rounded'][sl]).max())
                    meta['center_error']=max(meta['center_error'],err)
                    assert err<1e-9 and np.array_equal(logits.argmax(1),ctr[sl]),err
                t=time.perf_counter()
                winner=score.argmax(1)
                mixed=net.scores(p)
                lower=mixed.gather(1,winner[:,None])-mixed-bound[winner]
                lower.scatter_(1,winner[:,None],torch.inf)
                minimum=cpu(lower.amin(1))
                direct=logits.argmax(1)
                assert np.isfinite(logits).all()
                top=np.partition(logits,-2,axis=1)[:,-2:]
                assert np.all(top[:,1]-top[:,0]>pool.guard)
                match=(direct==ctr[sl])|(direct==mf[sl])
                screen=minimum>max(pool.guard,1e-6)
                # A direct counterexample suffices when neither requested reference matches.
                # Among matched rows, variation-screen successes need no search.
                solve=match&~screen
                x['direct'][i,sl]=direct
                x['scores'][i,sl]=logits
                x['screen'][i,sl]=minimum
                x['verdict'][i,sl]=np.where(screen&match,1,0)
                x['path'][i,sl]=np.where(~match,0,np.where(screen,1,2))
                meta['screen_s']+=time.perf_counter()-t
                baseline=i==0 or args.pilot
                idx=np.arange(len(direct)) if baseline else np.flatnonzero(solve)
                t=time.perf_counter()
                prob=cpu(p[idx])
                changed=np.flatnonzero((direct!=ctr[sl])|(direct!=mf[sl]))
                cp=cpu(p[changed])
                meta['transfer_s']+=time.perf_counter()-t
                if len(changed):
                    t=time.perf_counter()
                    u=np.repeat(cpu(starts[i:i+1,-1]),len(changed),0)
                    err=direct_cpu(cp,u,a,logits[changed])
                    assert err<1e-9
                    meta['direct_error']=max(meta['direct_error'],err)
                    meta['direct_replays']+=len(changed)
                    meta['direct_replay_s']+=time.perf_counter()-t
                if len(idx):
                    queue.append(bg.submit(verify,i,sl,prob,idx,match,screen,logits,baseline))
                    if len(queue)>=3:queue.pop(0).result()
            for task in queue:task.result()
            queue.clear()
            if i==0:
                assert np.array_equal((x['verdict'][0]==1)&(ctr==mf),a['sharp'][:n])
            if i in (0,1,4,16) or i%4==0 or i+1==A:
                print(seed,'contexts',i,'of',A-1,'sec',round(time.perf_counter()-t0,2),
                    'forward',round(meta['forward_s'],2),'exact',round(meta['exact_s'],2),'control',round(meta['all_control'],2),
                    'tests',meta['full_tests'],'gap',net.gap,flush=True)
                save(dict(meta,finished=i,total_s=time.perf_counter()-t0),out/'progress.json')
    pool.close()
    meta.update(min_gap=net.gap,near=net.near,elapsed=time.perf_counter()-t0)
    np.savez_compressed(out/'raw.npz',**x,center=ctr,mf=mf,truth=y,id=panel['test_id'][:n],sp=panel['test_sp'][:n])
    meta.update(starts_sha=sha(out/'starts.npy'),raw_sha=sha(out/'raw.npz'))
    save(meta,out/'run.json')
    print(seed,'finished',round(time.perf_counter()-t0,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--target',required=True);p.add_argument('--n',type=int,default=498)
    p.add_argument('--contexts',type=int,default=64);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--batch',type=int,default=64);p.add_argument('--pilot',action='store_true')
    p.add_argument('--seeds',type=int,nargs='+',default=[42,123,999])
    args=p.parse_args()
    for seed in args.seeds:run(args,seed)

