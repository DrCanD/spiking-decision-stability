"""D41 paired fine tuning. Inputs contain no evaluation windows."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
import argparse, csv, json, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F

SEEDS=(42,123,999,2027,31415,17,73,211,1013,4093)
ARMS=('frozen','centered','random')
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)
TIME=torch.arange(16)
LAG=TIME[:,None]-TIME
PROTOCOL=Path(__file__).with_name('protocol.md')
TRAIN_SHA='d81b9cc95ad653cb3a4915e281fce14ae7e5d17c06601824d671b653dd5ffb6e'

def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

def table(p,rows):
    with p.open('w',newline='',encoding='utf8') as file:
        wr=csv.DictWriter(file,list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def load(path):
    return {key.removeprefix('net.'):t.clone() for key,t in
            torch.load(path,weights_only=True,map_location='cpu').items()}

def frozen(root,s):
    d=root/'outputs/extension/har'
    p=d/f'crisp_{s}.pt'
    assert sha(p)==json.loads((d/f'pred_crisp_{s}.json').read_text())['weights']
    return p

def filt(x,w,key):
    h=-.5*torch.exp(w[key+'raw_lam'])
    a,b=torch.exp(h),.5*torch.expm1(h)/h
    impulse=((b*w[key+'mix'])[:,:,None] * a[:,:,None]**TIME).sum(1)
    k=impulse[:,LAG.clamp(min=0)]*(LAG>=0)
    return torch.bmm(x.permute(2,0,1),k.transpose(1,2)).permute(1,2,0)

def discrete(p,generator):
    with torch.no_grad():
        u=.5 if generator is None else torch.rand((len(p),1,p.size(-1)),generator=generator)
        count=(p.cumsum(1)+u).floor()
        z=torch.diff(count,dim=1,prepend=torch.zeros_like(count[:,:1]))
        assert ((z==0)|(z==1)).all()
    return z+(p-p.detach())

def predict(w,x,gen):
    for j in (0,1):
        key=f'layers.{j}.'
        x=F.linear(x,w[key+'proj.weight'],w[key+'proj.bias'])
        x=filt(x,w,key+'dend.')
        norm=key+'norm.'
        scale=w[norm+'weight']/torch.sqrt(w[norm+'running_var']+1e-5)
        x=(x-w[norm+'running_mean'])*scale+(w[norm+'bias']-w[key+'theta'])
        x=discrete(torch.sigmoid(x),gen)
    y=F.linear(x,w['readout.weight'],w['readout.bias'])
    return filt(y,w,'ro.')[:,1::2].mean(1)

def fit(x,y,path,s,orders,arm,out):
    w=load(path)
    pars=[v.requires_grad_() for k,v in w.items() if 'running_' not in k and not k.endswith('tracked')]
    assert len(pars)==18 and all(v.dtype==torch.float32 for v in pars)
    optim=torch.optim.AdamW(pars,lr=3e-4,weight_decay=1e-4)
    gen=torch.Generator().manual_seed(510000+s) if arm=='random' else None
    losses=[]
    for epoch,order in enumerate(orders,1):
        tot=steps=0
        for ix in torch.from_numpy(order).split(128):
            optim.zero_grad(set_to_none=True)
            loss=F.cross_entropy(predict(w,x[ix],gen),y[ix])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(pars,1.,error_if_nonfinite=True)
            optim.step()
            tot+=loss.item()*len(ix)
            steps+=1
        assert steps==46
        losses.append(dict(seed=s,train=arm,epoch=epoch,steps=steps,mean_loss=tot/len(x),
                           order_sha256=hashlib.sha256(order.astype('<i8').tobytes()).hexdigest()))
    original=load(path)
    for k,v in w.items():
        assert torch.isfinite(v).all()
        if not v.requires_grad:
            assert torch.equal(v,original[k])
    torch.save({k:v.detach() for k,v in w.items()},out)
    return losses

def main(a):
    metadata=json.loads((a.archive/'outputs/extension/har_data.json').read_text())['partitions']
    train,valid,test=[set(metadata[k]['subjects']) for k in ('train','valid','test')]
    assert (len(train),len(valid),len(test),len(train|valid|test))==(17,4,9,30)
    p=a.archive/'work/extension/har_train.npz'
    assert sha(p)==TRAIN_SHA==metadata['train']['sha256']
    d=np.load(p,allow_pickle=False)
    assert set(d['u'])==train and set(d['y'])==set(range(6))
    x=torch.from_numpy(d['x']).float().repeat_interleave(2,dim=1)
    y=torch.from_numpy(d['y']).long()
    assert x.shape==(5867,16,128) and y.shape==(5867,)
    rows,models=[],[]
    a.private.mkdir(exist_ok=True,parents=True)
    a.output.mkdir(exist_ok=True,parents=True)
    for s in SEEDS:
        path=frozen(a.archive,s)
        rng=np.random.default_rng(410000+s)
        orders=[rng.permutation(len(x)) for _ in range(4)]
        for arm in ARMS:
            out=path
            if arm!='frozen':
                out=a.private/f'{arm}_{s}.pt'
                progress=fit(x,y,path,s,orders,arm,out)
                rows.extend(progress)
                print(s,arm,round(progress[-1]['mean_loss'],6),flush=True)
            models.append(dict(seed=s,train=arm,sha256=sha(out),protocol_sha256=sha(PROTOCOL)))
    table(a.output/'optimization.csv',rows)
    table(a.output/'models.csv',models)
    print('Complete',len(models),'models',len(rows)*46,'updates',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--archive',required=True,type=Path)
    parser.add_argument('--private',required=True,type=Path)
    parser.add_argument('--output',type=Path,default=PROTOCOL.parent)
    main(parser.parse_args())
