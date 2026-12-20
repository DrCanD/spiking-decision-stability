"""Generate both permutations from prior voltages only, with no access to target summaries."""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[name]='1'
from pathlib import Path
import hashlib,json,time,datetime,numpy as np
here=Path(__file__).resolve().parent
src=here.parents[1]/'D33'
n=5000
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def stamp():return datetime.datetime.now().astimezone().isoformat()
def write(p,data):
    with p.open('x',encoding='utf8') as f:json.dump(data,f,indent=2)
def verify_source(p):
    h=sha(p)
    assert h==json.loads((src/'audit_sha256.json').read_text(encoding='utf8'))[p.relative_to(src).as_posix()]
    return h
def levels():
    a=np.array([0,n])
    for h in range(12):
        yield h,a.copy()
        b=np.empty(2*len(a)-1,dtype=np.int64);b[::2]=a;b[1::2]=(a[:-1]+a[1:])//2;a=b
def make():
    start=time.perf_counter()
    receipt=dict(start=stamp(),source_v=verify_source(src/'tf'/'v.npy'),code=sha(here/'partition.py'),protocol=sha(here/'PROTOCOL.md'))
    ids=np.random.default_rng(97000).permutation(10000)[:n]
    u=np.load(src/'tf'/'v.npy',mmap_mode='r')[ids].astype('d')
    assert u.shape==(n,2048) and np.isfinite(u).all()
    print(stamp(),'data',u.min(),u.max(),flush=True)
    def project(j,depth):
        assert len(j)>=2
        if depth==11:return j
        x=u[j]
        x-=x.mean(0)
        v=(x*x).sum(0)
        if v.max()>0:
            b=np.zeros(x.shape[1]);b[v.argmax()]=1.
            for _ in range(8):
                b=x.T@(x@b)
                b/=np.linalg.norm(b)
            t=x@b
            assert np.isfinite(t).all()
        else:t=np.zeros(len(x))
        order=j[np.lexsort((j,t))]
        k=len(j)//2
        return np.r_[project(order[:k],depth+1),project(order[k:],depth+1)]
    s0=time.perf_counter();pc=project(np.arange(n),0);s1=time.perf_counter()
    rnd=np.random.default_rng(340034).permutation(n);s2=time.perf_counter()
    assert np.array_equal(np.sort(pc),np.arange(n)) and np.array_equal(np.sort(rnd),np.arange(n))
    p=here/'partitions.npz'
    with p.open('xb') as f:np.savez_compressed(f,ids=ids,pca=pc,random=rnd)
    receipt.update(partitions=sha(p),pca_seconds=s1-s0,random_seconds=s2-s1,end=stamp(),elapsed=time.perf_counter()-start)
    write(here/'partitions.json',receipt)
    print(receipt)
if __name__=='__main__':make()
