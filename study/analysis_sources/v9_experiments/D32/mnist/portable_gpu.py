"""CUDA reassessment of the D32 MNIST pairs. No Internet, no training. FP32 and int64."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import sys,argparse,hashlib,time,json,zipfile,datetime
from pathlib import Path
import numpy as np
import torch,torch.nn.functional as F
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import ifbounds as ib
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def get(p):return json.loads(p.read_text(encoding='utf8'))
def sync():
    if torch.cuda.is_available():torch.cuda.synchronize()
def clock():sync();return time.perf_counter()
def host(v):return v.detach().cpu().numpy()
class Model:
    def __init__(self,name,data,device):
        self.u=.5 if name=='ltb' else 0.
        self.dev=device
        tensor=lambda k:torch.from_numpy(data[name+'_'+k]).to(device)
        self.layer=[(tensor(f'w{k}'),tensor(f'b{k}')) for k in range(3)]
        self.fc=tensor('w3'),tensor('b3')
        self.scaling=[[tensor(f's{k}{j}') for j in range(2)] for k in range(3)]
        self.slast=self.scaling[2][1]
        self.AB=ib.weights(self.fc,self.slast)
    def run(self,x,start=None):
        v=[self.u]*3 if start is None else start.copy()
        p0=F.conv2d(x,*self.layer[0])*self.scaling[0][0]
        currents=[];total=None
        for t in range(32):
            p=p0
            for k in range(3):
                if k:p=F.conv2d(z,*self.layer[k])*self.scaling[k][0]
                u=v[k]+p
                z=(u>=1).float();v[k]=u-z
                z=F.avg_pool2d(z*self.scaling[k][1],2)
            currents.append(p[:,:,:2,:2])
            s=F.linear(z.flatten(1),*self.fc)
            total=s if t==0 else total+s
        return total,v,torch.stack(currents,dim=1).reshape(len(x),32,128)
def summary(v):
    return dict(positive=int(np.sum((v[0]>ib.R).all(1))),negative=int(np.sum((v[1]<-ib.R).any(1))),
        unresolved=int(np.sum(~((v[0]>ib.R).all(1)|(v[1]<-ib.R).any(1)))))
def run(name,data,device,n,k,batch,dest):
    model=Model(name,data,device)
    prev=torch.from_numpy(data['images'][:16].astype(np.float32)/255).to(device)
    xx=torch.from_numpy(data['images'][16:16+n].astype(np.float32)/255).to(device)
    reset=data[name+'_reset']
    ref=reset[16:16+n].argmax(1)
    info=dict(model=name,n=n,k=k,backend=str(device),batch=batch,torch=torch.__version__,
              gpu=torch.cuda.get_device_name() if device.type=='cuda' else None,tf32=False,
              signed_denominator=ib.D,margin_scale=ib.Q,margin_uncertainty=ib.R)
    arrays=dict(ids=data['ids'][:n],prior=data['prior'][:k],ref=ref,label=data['y'][:n])
    s0=clock()
    pc,states,_=model.run(prev)
    info['prior_ref_decision_diff']=int(np.sum(host(pc).argmax(1)!=reset[:16].argmax(1)))
    for j,a in enumerate(states):
        old=data[name+'_prev'+str(j)]
        arrays['previous_'+str(j)]=host(a)
        info['prior_layer_'+str(j)]=dict(different=int(np.sum(old!=host(a))),total=a.numel(),max_abs=float(abs(old-host(a)).max()))
    # Separate GPU reset check for the primary CPU reference, without retargeting the margins.
    scores=[];curr=[]
    for j in range(0,n,batch):
        s,_,p=model.run(xx[j:j+batch])
        scores.append(s);curr.append(p)
    arrays['reset']=host(torch.cat(scores));base=torch.cat(curr)
    info['reset_decision_diff']=int(np.sum(arrays['reset'].argmax(1)!=ref))
    info['reset_score_maxerr']=float(np.max(abs(arrays['reset']-reset[16:16+n])))
    info['reset_seconds']=clock()-s0
    w=torch.from_numpy(ref).to(device)
    for mode in (1,2,3):
        obs={}
        timing=dict(fwd=0.,bound=0.,replay=0.)
        nbad=offbad=0
        with torch.no_grad():
            t0=clock()
            for first in range(0,n*k,batch):
                j=torch.arange(first,min(n*k,first+batch),device=device)
                ix=j//k;r=j%k
                src=states[-1][r]
                u=src[:,:,:2,:2].reshape(len(ix),128)
                a=clock()
                if mode==1:
                    p=base[ix];s=ib.replay_tail(p,u,model.slast,model.fc)
                else:
                    start=[states[l][r] if l>=3-mode else model.u for l in range(3)]
                    s,_,p=model.run(xx[ix],start)
                timing['fwd']+=clock()-a
                a=clock()
                z,upper,bad,rawbad=ib.bounds(p,u,w[ix],model.AB)
                nbad+=bad;offbad+=rawbad
                timing['bound']+=clock()-a
                a=clock()
                z['scores']=s
                z['hybrid']=ib.replay_tail(p,ib.representable(upper),model.slast,model.fc)
                timing['replay']+=clock()-a
                for key,v in z.items():obs.setdefault(key,[]).append(host(v))
        m={h:np.concatenate(v).reshape(n,k,*v[0].shape[1:]) for h,v in obs.items()}
        mref=m['scores'].argmax(2)
        hyb=m['hybrid'].argmax(2)
        assert np.isfinite(m['scores']).all() and np.isfinite(m['hybrid']).all()
        fp=mref!=ref[:,None];hc=hyb!=ref[:,None]
        pilot=data[name+'_pilot'][mode-1,:min(100,n),:min(4,k)]
        gp=m['scores'][:len(pilot),:pilot.shape[1]]
        info[str(mode)]=dict(elapsed=clock()-t0,components=timing,offgrid_currents=nbad,
                 offgrid_raw=offbad,matched=summary((m['ml'],m['mu'])),hybrid=summary((m['hl'],m['hu'])),
                 changed_matched_pairs=int(fp.sum()),changed_matched_targets=int(fp.any(1).sum()),
                 unmatched_raw_pair_indicator=int(np.sum((m['mu']< -ib.R)!=fp)),
                 hybrid_negative_pairs_fp32_found=int((hc&(m['hu']< -ib.R)).sum()),
                 hybrid_negative_pairs=int((m['hu']< -ib.R).sum()),
                 pilot_max_score_error=float(np.max(abs(gp-pilot))),pilot_decisions_different=int(np.sum(gp.argmax(2)!=pilot.argmax(2))))
        arrays.update({str(mode)+'_'+key:v for key,v in m.items()})
        print(name,mode,info[str(mode)],flush=True)
    np.savez_compressed(dest/(name+'.npz'),**arrays)
    info['total_s']=clock()-s0
    (dest/(name+'.json')).write_text(json.dumps(info,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    p.add_argument('--batch',type=int,default=400)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--output',default='D32_gpu')
    opts=p.parse_args()
    assert opts.batch>0 and opts.batch<=1024
    dest=Path(opts.output).resolve();dest.mkdir(exist_ok=False)
    assert sha(HERE/'frozen.npz')==get(HERE/'frozen.json')['data']
    torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True;torch.use_deterministic_algorithms(True)
    device=torch.device(opts.device)
    n,k=(100,4) if opts.pilot else (5000,16)
    data=dict(np.load(HERE/'frozen.npz',allow_pickle=False))
    for name in ['ltb','robust']:run(name,data,device,n,k,opts.batch,dest)
    receipt=dict(backend=str(device),n=n,k=k,files={p.name:sha(p) for p in dest.glob('*')},
        sources={name:sha(HERE/name) for name in ['frozen.npz','frozen.json','portable_gpu.py','ifbounds.py']})
    (dest/'receipt.json').write_text(json.dumps(receipt,indent=2))
    out=dest.with_suffix('.zip')
    with zipfile.ZipFile(out,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(dest.glob('*')):z.write(f,f.name)
    print('D32',out,sha(out))
