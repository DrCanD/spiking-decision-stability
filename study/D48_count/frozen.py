"""Frozen HAPT models. Evaluation helpers from D40, no training or solver."""
from pathlib import Path
import sys,hashlib
import numpy as np
from scipy import signal,special
HASH={42: '0dabd156de9ce978a409890765588a6f8c2020318916e460fff05f06dbdb8427', 123: '722181d3ee2dc86adb240ef229ed5d8766037165351a5917d1a7dbca37f1b6e8', 999: 'fed4bf1fe11196edfa8120a44af2b13dc2c7788839f7097c0d57f9f4909cf119', 2027: 'f2ca3c827e63f68b454be8c5e3625e7d245bb934018a0d2fa184f75a6b26d3c7', 31415: 'f561b3d6c8fd9da37a807347b3cf0b3fb4ab38fa89e7eb6dd6f2902906969a77', 17: '9fd3618a0e553c8a4291d84978375a1bdde971c9ff450424c357754fb7fc763b', 73: '73a0f01af7b268ab1ed160c6da0eb7ec57ee8c8ec31535c0dec0ad78f9c2083d', 211: '3eafd46206e3d1cbdd7424ea1908d6f595d625f22bf7bb7a8e8a364bfd50a984', 1013: '07756e4979bc0c677f36992937237d1e2a9a4a96df042447ec6849f0857adf93', 4093: 'ff768fc3911d5a4daa5aca49310f594347070c95ec423854c6daec6392a0b920'}
SEEDS=list(HASH)
def sha(file):
    with open(file,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def weights(s):
    import torch
    torch.set_num_threads(1)
    path=Path(sys.argv[1])/f'crisp_{s}.pt'
    assert sha(path)==HASH[s]
    return {k.removeprefix('net.'):v.numpy().astype('d') for k,v in torch.load(path,weights_only=True,map_location='cpu').items()},sha(path)

def groups(seq):
    p=np.flatnonzero(np.r_[True,seq[1:]!=seq[:-1]])
    assert len(np.unique(seq))==len(p)
    return [slice(i,j) for i,j in zip(p,np.r_[p[1:],len(seq)])]
def poles(w,key,dt):
    d=-np.exp(w[key+'raw_lam'])*dt
    return np.exp(d),np.expm1(d)/d*dt,w[key+'mix']
def kernel(w,key,dt,t):
    a,b,m=poles(w,key,dt)
    return ((b*m)[:,:,None]*np.power(a[:,:,None],np.arange(t))).sum(1)
def filt(x,w,key,dt,ranges=None):
    n,t,h=x.shape
    if ranges is None:
        g=kernel(w,key,dt,t)
        lag=np.arange(t)[:,None]-np.arange(t)
        k=g[:,lag.clip(min=0)]*(lag>=0)
        return np.einsum('htj,njh->nth',k,x)
    a,b,m=poles(w,key,dt)
    out=np.zeros_like(x)
    for seg in ranges:
        seq=x[seg].reshape(-1,h)
        y=out[seg].reshape(-1,h)
        for j in range(h):
            for k in range(m.shape[1]):y[:,j]+=signal.lfilter([b[j,k]*m[j,k]],[1.,-a[j,k]],seq[:,j])
    return out
def layer(w,x,l,dt=.5,ranges=None):
    k='layers.'+str(l)+'.'
    x=x@w[k+'proj.weight'].T+w[k+'proj.bias']
    x=filt(x,w,k+'dend.',dt,ranges)
    x-=w[k+'norm.running_mean']
    x*=w[k+'norm.weight']/np.sqrt(w[k+'norm.running_var']+1e-5)
    x+=w[k+'norm.bias']-w[k+'theta']
    return special.expit(x,out=x)
def read(w,x,dt=.5,ranges=None):
    y=filt(x@w['readout.weight'].T+w['readout.bias'],w,'ro.',dt,ranges)
    return y[:,(1 if dt==.5 else 0)::int(1/dt)].mean(1)

def bits(p,kind,age,tracker,prev_p=None):
    A=np.cumsum(p,axis=1)
    stop=A[:,-1]
    u=np.empty_like(stop);u.fill(.5)
    if kind in ['carry','periodic']:
        for i in range(1,len(p)):
            if age[i]==0 or (kind=='periodic' and age[i]%4==0):continue
            u[i]=(u[i-1]+stop[i-1])%1.
    elif kind=='previous':
        if prev_p is not None:stop=prev_p.cumsum(1)[:,-1]
        idx=np.flatnonzero(age>0)
        u[idx]=(.5+stop[idx-1])%1.
    else:assert kind=='reset'
    v=A+u[:,None,:];g=np.abs(v-np.rint(v)).min()
    tracker.append(g)
    z=np.diff(np.floor(v),axis=1,prepend=0.)
    assert ((z==0)|(z==1)).all()
    return z
