"""Independent binary64 replay of the archived CRISP digit networks."""
from trigger import ARCHIVE, FROZEN, RAW, SYMBOL, read, sha, events, transcript, who
import numpy as np
from scipy.special import expit
import torch, h5py

def coded(t,a):
    assert len(t)>0
    step=np.minimum(15,(16*(t-t[0])/max(t[-1]-t[0],1.e-12)).astype('int64'))
    return np.log1p(np.bincount(64*step+a,minlength=1024).reshape(8,128)).astype('float32')
def normalize(x,norm):
    mu,sd=norm
    return ((np.asarray(x)-mu)/sd).astype('float32')
def reference(part):
    path=ARCHIVE/'work/decision'/('audio_'+part+'.npz')
    assert sha(path)==read(FROZEN/'data.json')['parts'][part]['sha']
    with np.load(path,allow_pickle=False) as z:
        return dict(z)
def normalization(parts=('train','valid')):
    norm=None
    with h5py.File(RAW,'r') as h:
        for part in parts:
            z=reference(part)
            keys=z['ids'].tolist()
            src='test' if part=='test' else 'train'
            assert keys==sorted(k.decode() for k in h[src+'_labels'] if len(transcript(k.decode()))==1
                and who(k.decode()) in set(z['g']))
            assert np.array_equal(z['y'],[SYMBOL.index(transcript(k)) for k in keys])
            x=np.stack([coded(*events(h,src,k)) for k in keys])
            if part=='train':
                norm=x.mean((0,1),dtype='float64'),np.maximum(x.std((0,1),dtype='float64'),1.e-8)
            assert np.array_equal(normalize(x,norm),z['x'])
    return norm
def weights(i):
    p=FROZEN/('crisp_%d.pt'%i)
    r=FROZEN/('pred_crisp_%d.json'%i)
    assert sha(r)==read(FROZEN/'freeze.json')['predictions'][r.name]
    assert sha(p)==read(r)['weights']
    return {k.removeprefix('net.'):v.numpy().astype('float64') for k,v in
            torch.load(p,weights_only=True,map_location='cpu').items()}
def filt(w,key,x,dt):
    a=-np.exp(w[key+'raw_lam'])
    impulse=w[key+'mix']*np.expm1(a*dt)/a
    t=np.arange(x.shape[1])
    g=(impulse[:,:,None]*np.exp((a*dt)[:,:,None]*t)).sum(1)
    lag=t[:,None]-t
    mat=g[:,np.maximum(0,lag)]*(lag>=0)
    return np.einsum('htj,njh->nth',mat,x)
def layer(w,i,x,dt=.5):
    k='layers.%d.'%i
    y=filt(w,k+'dend.',x@w[k+'proj.weight'].T+w[k+'proj.bias'],dt)
    y-=w[k+'norm.running_mean']
    y*=w[k+'norm.weight']/np.sqrt(w[k+'norm.running_var']+1.e-5)
    y+=w[k+'norm.bias']-w[k+'theta']
    return expit(y,out=y)
def scores(w,z,dt=.5):
    x=z@w['readout.weight'].T+w['readout.bias']
    v=filt(w,'ro.',x,dt)
    return v[:,(1 if dt==.5 else 0)::int(1/dt)].mean(1)
def validate(i,w,test=False):
    part='test' if test else 'valid'
    z=reference(part)
    x=z['x'].astype('float64')
    m=scores(w,layer(w,1,layer(w,0,x,1.),1.),1.)
    if test:
        path=FROZEN/('test_crisp_%d.npz'%i)
        assert sha(path)==read(path.with_suffix('.json'))['sha']
        with np.load(path,allow_pickle=False) as a:
            assert np.array_equal(z['ids'],a['ids'])
            mismatches=int((m.argmax(1)!=a['base']).sum())
            assert mismatches==0
            return mismatches
    path=FROZEN/('val_crisp_%d.npz'%i)
    assert sha(path)==read(FROZEN/('pred_crisp_%d.json'%i))['aux']
    with np.load(path,allow_pickle=False) as a:
        assert np.array_equal(z['ids'],a['ids'])
        assert np.array_equal(m.argmax(1),a['teacher'].argmax(1))
        err=np.max(abs(m-a['teacher']))
        assert err<.001
        return float(err)
def rounded(x):
    return np.diff(np.floor(x.cumsum(1)+.5),axis=1,prepend=0.)
def reset(w,x):
    preds=[]
    for j in range(0,len(x),1024):
        z=x[j:j+1024].astype('float64').repeat(2,1)
        z=rounded(layer(w,0,z))
        z=rounded(layer(w,1,z))
        preds.extend(scores(w,z).argmax(1))
    return np.array(preds)
