"""Evaluate fixed and optionally detector-triggered streams. No gradient calculation."""
from train import SEEDS, ARMS, frozen, sha, load, table, PROTOCOL, predict
from scipy.special import expit
from pathlib import Path
import argparse, csv, json, numpy as np, torch
MODES=('center','last','both')
FIXED='fc2a821816eb96c07305e65d3dd51b6dec963cc245e13c5943239b38f67fb80c'

def filt(x,w,key):
    d=-np.exp(w[key+'raw_lam'])*.5
    a,b=np.exp(d),np.expm1(d)/d*.5
    t=np.arange(x.shape[1])
    g=((b*w[key+'mix'])[:,:,None]*np.power(a[:,:,None],t)).sum(1)
    lag=t[:,None]-t
    k=g[:,lag.clip(min=0)]*(lag>=0)
    return np.einsum('htj,njh->nth',k,x)

def layer(w,x,j):
    k=f'layers.{j}.'
    y=filt(x@w[k+'proj.weight'].T+w[k+'proj.bias'],w,k+'dend.')
    y-=w[k+'norm.running_mean']
    y*=w[k+'norm.weight']/np.sqrt(w[k+'norm.running_var']+1e-5)
    y+=w[k+'norm.bias']-w[k+'theta']
    return expit(y,out=y)

def spikes(p,first,carry):
    A=np.cumsum(p,axis=1)
    u=np.full_like(A[:,-1],.5)
    if carry:
        for i in range(1,len(p)):
            if not first[i]:
                u[i]=(u[i-1]+A[i-1,-1])%1.
    z=np.diff(np.floor(A+u[:,None,:]),axis=1,prepend=0.)
    assert ((z==0)|(z==1)).all()
    return z

def scores(w,x,first):
    p1=layer(w,x,0)
    p2=layer(w,spikes(p1,first,False),1)
    p2both=layer(w,spikes(p1,first,True),1)
    out=[]
    for p,carry in ((p2,False),(p2,True),(p2both,True)):
        z=spikes(p,first,carry)
        y=filt(z@w['readout.weight'].T+w['readout.bias'],w,'ro.')
        out.append(y[:,1::2].mean(1))
    return np.stack(out)

def metrics(y,pred,ref):
    stable=y>=0
    d=dict(all_n=len(y),stable_n=stable.sum(),changes=(pred!=ref).sum(),
           stable_changes=(pred[stable]!=ref[stable]).sum(),correct=(pred==y).sum(),
           lost=((ref==y)&(pred!=y)).sum(),gained=((ref!=y)&(pred==y)).sum(),
           stable_switch_wrong=((pred!=ref)&(pred!=y)&(ref!=y)&stable).sum())
    assert d['correct']==(ref==y).sum()-d['lost']+d['gained']
    assert d['stable_changes']==d['lost']+d['gained']+d['stable_switch_wrong']
    for j in range(6):
        d[f'class_{j}']=(y==j).sum()
        d[f'hit_{j}']=((y==j)&(pred==j)).sum()
        d[f'pred_{j}']=(pred==j).sum()
    return d

def evaluate(a,study,path):
    parts=json.loads((a.archive/'outputs/extension/har_data.json').read_text())['partitions']
    d=np.load(path,allow_pickle=False)
    ix=(d['lane']==0) if study=='fixed' else np.ones(len(d['x']),dtype=bool)
    x=d['x'][ix].astype('d').repeat(2,axis=1)
    u,session,y,start=[d[k][ix] for k in ('user','session','label','start')]
    first=np.r_[True,session[1:]!=session[:-1]]
    assert set(u)==set(parts['test']['subjects'])
    assert first.sum()==len(np.unique(session))==19
    assert np.all((np.diff(u)==0)|first[1:])
    assert np.all((np.diff(start)>0)|first[1:])
    if study=='fixed':
        assert sha(path)==FIXED and np.all((np.diff(start)==128)|first[1:])
        assert (len(y),(y>=0).sum())==(2531,1440)
    assert set(y)<=set(range(-1,6)) and x.shape==(len(y),16,128)
    with (a.output/'models.csv').open() as f:
        hashes={(int(r['seed']),r['train']):r['sha256'] for r in csv.DictReader(f)}
    assert len(hashes)==30
    rows,checks,individuals=[],[],{}
    for s in SEEDS:
        for arm in ARMS:
            model=frozen(a.archive,s) if arm=='frozen' else a.private/f'{arm}_{s}.pt'
            assert sha(model)==hashes[s,arm]
            tensors={k:v.double() for k,v in load(model).items()}
            w={k:v.numpy() for k,v in tensors.items()}
            sc=scores(w,x,first)
            labels=sc.argmax(2)
            assert np.isfinite(sc).all() and (labels[:,first]==labels[0,first]).all()
            check=predict(tensors,torch.from_numpy(x[:32]),None).numpy()
            err=np.max(np.abs(sc[0,:len(check)]-check))
            assert err<1e-10
            delta=''
            if arm=='frozen' and study=='fixed':
                original=np.load(a.baseline/f'stream_{s}.npz')
                select=[list(original['names']).index(m) for m in MODES]
                assert np.array_equal(labels,original['pred'][select][:,ix])
                delta=np.max(np.abs(sc-original['scores'][select][:,ix]))
                assert delta<1e-10
            checks.append(dict(seed=s,train=arm,input_sha256=sha(path),n=len(y),
                               sessions=first.sum(),participants=len(set(u)),stable=(y>=0).sum(),
                               max_reset_score_error_torch_32=err,max_score_error_archive=delta))
            individuals[f'{arm}_{s}']=labels
            for m,p in zip(MODES,labels):
                for k,who in enumerate(np.unique(u)):
                    keep=u==who
                    rows.append(dict(seed=s,train=arm,mode=m,cluster=k+1,
                                     **metrics(y[keep],p[keep],labels[0,keep])))
        print(study,s,flush=True)
    np.savez_compressed(a.private/f'{study}_predictions.npz',modes=MODES,**individuals)
    table(a.output/f'{study}_counts.csv',rows)
    table(a.output/f'{study}_checks.csv',checks)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',required=True,type=Path)
    p.add_argument('--private',required=True,type=Path)
    p.add_argument('--output',type=Path,default=PROTOCOL.parent)
    p.add_argument('--fixed',type=Path)
    p.add_argument('--baseline',type=Path)
    p.add_argument('--detected',type=Path)
    a=p.parse_args()
    if a.fixed:
        assert a.baseline is not None
        evaluate(a,'fixed',a.fixed)
    if a.detected:
        evaluate(a,'detected',a.detected)
