"""Independent D33 4-tick DeepEISNN VGG8 replication. Run with a fresh Python process."""
import sys,time,hashlib,json,io
from pathlib import Path
from fractions import Fraction as F
import numpy as np,torch
from torch.nn.functional import conv2d,avg_pool2d
from safetensors.torch import load
import pyarrow.parquet as pq
from PIL import Image
root=Path(__file__).resolve().parent
files={
 'vgg.safetensors':('vwOvOwv/DeepEISNN/resolve/fd52df51e21c3c0a92fe3c31bf649d94f54d6c1f/CIFAR10-VGG8/model.safetensors','41e240a77081a29158ab276b328c0fae7e782c44a51553fbf5945b8c5857f53a'),
 'cifar.parquet':('datasets/uoft-cs/cifar10/resolve/0b2714987fa478483af9968de7c934580d0bb9a2/plain_text/test-00000-of-00001.parquet','841389e6f2d64f28bf17310e430aebac20ec3ba611a3c5e231dc93c645ce84de')}
def read(name):
    url,h=files[name]
    p=(Path(sys.argv[1]) if len(sys.argv)>1 else root)/name
    b=p.read_bytes()
    assert hashlib.sha256(b).hexdigest()==h
    print(name,h,flush=True)
    return b
def lif(cur,v=0):
    zz=[]
    for p in cur:
        q=0.5*v+p
        z=(q>=1).float()
        v=q-z
        zz.append(z)
    return torch.stack(zz),v
def currents(x,w):
    x=x[None].repeat(4,1,1,1,1).flatten(0,1).contiguous()
    for i in (2,9,16,23,30):
        ee=conv2d(x,w(i,'conv_ee.weight'),padding=1)
        ie=conv2d(x,w(i,'conv_ie.weight'),padding=1)
        def inhibit(v):
            return (w(i+1,'weight_ei')@v.permute(2,3,1,0)).permute(3,2,0,1)
        denom=inhibit(w(i+1,'gain_i')*ie)
        m=denom==0
        denom=torch.where(m,denom.masked_fill(m,float('inf')).flatten(1).amin(1)[:,None,None,None],denom)
        p=w(i+1,'gain_e')*(ee-inhibit(ie))/denom+w(i+1,'bias')
        p=p.view(4,-1,*p.shape[1:])
        if i==30:return p
        x=avg_pool2d(lif(p)[0].flatten(0,1).contiguous(),2)
def scores(z,ee,ie,ei):
    pooled=avg_pool2d(z.flatten(0,1).contiguous(),2).flatten(1)
    return ((ee@pooled.T).T-(ei@(ie@pooled.T)).T).view(4,-1,10).mean(0)
def integer_weights(ee,ie,ei):
    a,b,c=[np.array([[F(float(y)) for y in row] for row in v],dtype=object) for v in (ee,ie,ei)]
    exact=a-c@b
    # Rounded A before pooling. Each class error <= 4096/Q before final division by 16.
    Q=1<<40
    R=np.array([[round(y*Q) for y in row] for row in exact],dtype=np.int64)
    assert int(abs(R).max())*8192<2**60
    return R,Q
def bounds(p,check=True):
    # Inputs are exact dyadic rationals. Integer scale absorbs all four threshold tests.
    d=1<<50
    a=p.double()*d;b=a.long()
    assert torch.equal(a,b.double()) and p.abs().max()<100
    # Counter in numerator on the common scale. Strict upper initial endpoint uses one unit below d.
    def endpoint(v):
        n=0
        for j,row in enumerate(b):
            v=v+row*(2<<j)
            z=v>=d*(2<<j)
            v=v-z.long()*(d*(2<<j))
            n=n+z.byte()
        return n
    lo,hi=endpoint(0),endpoint(d-1)
    if check:
        t=[];s=0
        for j,row in enumerate(b):
            s=s+row*(2<<j)
            t.append(d*(2<<j)-s)
        m=torch.full_like(lo,5);M=torch.zeros_like(m)
        for word in range(16):
            l=torch.zeros_like(t[0]);h=l+d
            for j in range(4):
                cut=t[j]+(word% (1<<j))*2*d
                if word>>j&1:l=torch.maximum(l,cut)
                else:h=torch.minimum(h,cut)
            ok=l<h
            n=bin(word).count('1')
            m=torch.where(ok&(m>n),n,m)
            M=torch.where(ok&(M<n),n,M)
        assert torch.equal(m,lo) and torch.equal(M,hi)
    return lo,hi
def margin(lo,hi,r,R):
    a=lo.reshape(-1,512,4).sum(2,dtype=np.int64)
    b=hi.reshape(-1,512,4).sum(2,dtype=np.int64)
    base=a@R.T
    mat=np.empty((len(r),10),dtype=np.int64)
    for c in range(10):
        i=r==c
        delta=R[c]-R
        mat[i]=a[i]@delta.T+(b[i]-a[i])@np.minimum(0,delta).T
    mat[np.arange(len(r)),r]=2**62
    return mat,base
def run():
    torch.set_num_threads(2);torch.set_grad_enabled(False)
    torch.backends.cudnn.deterministic=True
    torch.backends.cuda.matmul.allow_tf32=False
    weights={k:(v if k.endswith('bias') else v.clamp_min(0)).cuda() for k,v in load(read('vgg.safetensors')).items()}
    def w(i,name):return weights['layers.'+str(i)+'.'+name]
    ee,ie,ei=w(38,'weight_ee'),w(38,'weight_ie'),w(39,'weight_ei')
    R,Q=integer_weights(*[x.cpu().numpy() for x in (ee,ie,ei)])
    table=pq.read_table(io.BytesIO(read('cifar.parquet')),use_threads=False)
    y=table['label'].to_numpy().astype('i')
    x=np.stack([np.asarray(Image.open(io.BytesIO(d['bytes'])).convert('RGB')) for d in table['img'].to_pylist()])
    assert x.shape==(10000,32,32,3) and np.array_equal(np.bincount(y),np.full(10,1000))
    x=torch.from_numpy(x.transpose(0,3,1,2).copy()).float().div_(255).cuda()
    out=root/'replica';out.mkdir()
    t=time.perf_counter()
    for tf in (True,False):
        prefix='tf' if tf else 'fp'
        torch.backends.cudnn.allow_tf32=tf
        data=[]
        for i in range(0,len(y),50):
            p=currents(x[i:i+50],w)
            z,v=lif(p)
            logits=scores(z,ee,ie,ei)
            lo,hi=bounds(p)
            data.append([logits,v,lo,hi,p])
            if i%2000==0:print(prefix,i,round(time.perf_counter()-t,2),flush=True)
        logits,V,lo,hi,P=[torch.cat(items,dim=int(k==4)) for k,items in enumerate(zip(*data))]
        r=logits.argmax(1).cpu().numpy()
        mat,base=margin(lo.cpu().numpy(),hi.cpu().numpy(),r,R)
        rival=mat.argmin(1)
        worst=mat.min(1)
        U=torch.from_numpy((R[r]<R[rival]).astype('f')).cuda()[:,:,None,None]*(1-2**-24)
        cand=[]
        for i in range(0,len(r),50):
            cand.append(scores(lif(P[:,i:i+50],U[i:i+50])[0],ee,ie,ei))
        cand=torch.cat(cand).cpu().numpy()
        m=worst< -8192
        res=dict(mode=prefix,n=len(y),correct=int((r==y).sum()),refs_differ=int((base.argmax(1)!=r).sum()),certified=int((worst>8192).sum()),unresolved=int((abs(worst)<=8192).sum()),negative=int(m.sum()),fp32_replays_changed=int((m&(cand.argmax(1)!=r)).sum()),device=torch.cuda.get_device_name(),torch=str(torch.__version__),elapsed=time.perf_counter()-t)
        print(json.dumps(res),flush=True)
        (out/(prefix+'.json')).write_text(json.dumps(res,indent=2))
        np.savez_compressed(out/(prefix+'.npz'),r=r,y=y,reset=logits.cpu().numpy(),margins=mat,rival=rival,witness=cand,R=R,Q=Q,base=base)
        # Keep currents in the temporary work directory. Do not include them in the downloaded archive.
        np.save(root/(prefix+'_cur.npy'),P.transpose(0,1).reshape(10000,4,-1).cpu().numpy())
        np.save(root/(prefix+'_v.npy'),V.reshape(10000,-1).cpu().numpy())
        del P,V,data
if __name__=='__main__':run()
