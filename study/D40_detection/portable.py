"""Portable fallback for the original HAPT preprocessing and frozen models.

The final-counter check enumerates each unit's possible binary trains and
bounds score differences using signed integers. It requires no native solver.
"""
from pathlib import Path
from fractions import Fraction as Fr
import io, sys, hashlib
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
def rd341(z,exp,id):
    def load(name):return np.loadtxt(io.BytesIO(z.read(f'RawData/{name}_exp{exp:02d}_user{id:02d}.txt')))
    return np.column_stack((load('acc'),load('gyro')))

def prep(x,mu,sd):
    v=((x-mu)/sd).reshape(len(x),8,8,2,9).mean(3).reshape(len(x),8,72)
    return np.pad(v.astype('float32'),((0,0),(0,0),(0,56)))
def lp(x,order,fc):
    b,a=signal.butter(order,fc,fs=50.)
    v,_=signal.lfilter(b,a,x,axis=0,zi=signal.lfilter_zi(b,a)[:,None]*x[0])
    return v
def causal(x):
    v=np.pad(x,((2,0),(0,0)),mode='edge')
    v=np.median(np.lib.stride_tricks.sliding_window_view(v,3,axis=0),axis=-1)
    raw=lp(v,3,20.)
    acc=raw[:,:3];body=acc-lp(acc,1,.3)
    return np.column_stack([body,raw[:,3:],acc]).astype('float32')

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
def qcoef(w):
    # z at step t contributes kernel[t'-t] to the output at t' in 1,3,...,15 (zero based).
    g=kernel(w,'ro.',.5,16)
    q=np.array([g[:,(np.arange(1,16,2)-t)[np.arange(1,16,2)>=t]].sum(1)/8 for t in range(16)])
    return q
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

def certify(w,p,center_z,scores,target):
    # Derive integer readout coefficients and conservative rounding radius.
    n,t,h=p.shape
    q=qcoef(w)
    G=w['readout.weight'].T[:,None,:]*q[None]
    bias=w['readout.bias']
    Q=2**48
    g=np.rint(G*Q).astype('int64')
    b=np.array([round(Q*Fr(float(bb))*sum(Fr(float(xx)) for xx in qq))
                for bb,qq in zip(bias,q.T)],dtype='int64')
    radius=2*(t*h+1)
    assert 8*max(abs(g).sum((0,1))+abs(b))<2**63
    sharp=[]
    for start in range(0,n,32):
        sub=slice(start,start+32)
        v=p[sub].transpose(0,2,1)
        # Exact integers for all dyadic prefix sums in each batch.
        frac=[float(z).as_integer_ratio() for z in v.flat]
        den=max(2,max(y for x,y in frac))
        prefixes=np.cumsum(np.array([x*(den//y) for x,y in frac],dtype=object).reshape(v.shape),axis=2)
        base=(prefixes//den).astype('int64')
        rem=prefixes%den
        mid=base+(rem>=den//2)
        assert np.array_equal(np.diff(mid,axis=2,prepend=0),center_z[sub].transpose(0,2,1))
        # At phase 0 and each valid breakpoint, enumerate the whole train.
        # A zero remainder cannot induce a breakpoint in [0,1).
        jump=(rem[...,None,:]>=rem[...,None]) & (rem[...,None]>0)
        shifted=base[:,:,None,:]+jump
        trains=np.diff(np.concatenate([base[:,:,None,:],shifted],axis=2),axis=3,prepend=0)
        assert ((trains==0)|(trains==1)).all()
        contrib=trains@g[None]
        y=target[sub]
        diff=np.take_along_axis(contrib,y[:,None,None,None],axis=3)-contrib
        best=diff.min(axis=2).sum(axis=1)+b[y,None]-b
        best[np.arange(len(y)),y]=np.iinfo('int64').max
        gap=best.min(axis=1)
        assert (abs(gap)>radius).all()
        sharp.extend(gap>radius)
    mask=np.asarray(sharp)
    return dict(sharp=mask),dict(sharp=mask.sum(),reversed=(~mask).sum(),unresolved=0)
