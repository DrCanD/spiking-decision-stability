"""D27 pinned fused weights, 32 ticks, serial IF updates. Signed currents are never clipped."""
import os,sys,time,json,csv,hashlib,gzip,numpy as np
from pathlib import Path
sys.dont_write_bytecode=True
HERE=Path(__file__).resolve().parent
D27=HERE.parents[1]/'03_Deneyler'/'D27'
sys.path.insert(0,str(D27))
import audit as d27
import torch
import torch.nn.functional as F
torch.set_num_threads(2)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
d27.np=np; d27.torch=torch
def digest(f):
    with f.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sources():
    d27.verify()
    x=d27.images('t10k',10000)
    y=d27.labels()
    ann=np.load(D27/'results/ann_scores.npy').argmax(1)
    order=np.random.default_rng(97000).permutation(len(y))
    return x,y,ann,order
def target(model):return HERE/model
def conv_args(s,k):return s[f'network.{k}.weight'],s[f'network.{k}.bias']
class Net:
    def __init__(self,model):
        self.model=model
        key='ltb_spiking_' if model=='ltb' else 'spiking_'
        self.u=.5 if model=='ltb' else 0.
        self.path=D27/'results'/(model+'_state.npz')
        s={k:torch.from_numpy(v) for k,v in np.load(self.path).items()}
        self.layers=[conv_args(s,k) for k in [0,4,8]]
        self.fc=conv_args(s,13)
        self.scale=[[s[f'network.{key}{k}.scaler{j}.scale'].reshape(1,-1,1,1) for j in range(2)] for k in range(3)]
        self.shape=[(32,d,d) for d in [26,11,3]]
    def run(self,x,states=None,need_last=False):
        # The third layer is 3x3 before the last 2x2 pooling window.
        v=[self.u]*3 if states is None else states.copy()
        p1=F.conv2d(x,*self.layers[0])*self.scale[0][0]
        history=[];total=None
        for t in range(32):
            p=p1
            for k in range(3):
                if k:
                    p=F.conv2d(z,*self.layers[k])*self.scale[k][0]
                charge=v[k]+p
                z=(charge>=1).float()
                v[k]=charge-z
                z=F.avg_pool2d(z*self.scale[k][1],2)
            if need_last:history.append(p[:,:,:2,:2])
            y=F.linear(z.flatten(1),*self.fc)
            total=y if t==0 else total+y
        return total.numpy(),v,torch.stack(history,1).numpy() if need_last else None
def mmap(f,shape):return np.lib.format.open_memmap(f,mode='w+',dtype='f',shape=shape)
def reset(model,n=10000):
    t0=time.perf_counter()
    x,y,ann,order=sources()
    net=Net(model)
    old=np.load(D27/'results'/(model+'_scores.npy'))[:,-1].copy()
    folder=target(model) if n==10000 else HERE/('pilot_'+model)
    folder.mkdir(exist_ok=False)
    state=[mmap(folder/f'state{k}.npy',(n,*s)) for k,s in enumerate(net.shape)]
    last=mmap(folder/'signed.npy',(n,32,32,2,2))
    scores=np.empty_like(old[:n])
    for j in range(0,n,50):
        ix=slice(j,j+50)
        scores[ix],v,last[ix]=net.run(x[ix],need_last=True)
        for k,t in enumerate(v):state[k][ix]=t.numpy()
        if j%1000==0 or j+50==n:
            print(model,j+50,round(time.perf_counter()-t0,2),float(abs(scores[ix]-old[ix]).max()),flush=True)
    for arr in [last,*state]:arr.flush()
    diff=scores-old[:n]
    assert np.array_equal(scores.argmax(1),old[:n].argmax(1))
    assert np.max(abs(diff))<1e-6
    np.savez(folder/'base.npz',label=y[:n],ann=ann[:n],reset=scores,order=order)
    stats=dict(model=model,checkpoint=d27.HASHES[d27.WEIGHTS],weights=digest(net.path),n=n,
               max_score_error=float(abs(diff).max()),differences=int(np.count_nonzero(diff)),
               seconds=time.perf_counter()-t0,thread_count=torch.get_num_threads(),
               code=digest(HERE/'cnn.py'),protocol=digest(HERE/'PROTOCOL.md'))
    (folder/'base.json').write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)
if __name__=='__main__':
    for model in ('ltb','robust'):reset(model,200 if '--pilot' in sys.argv else 10000)
