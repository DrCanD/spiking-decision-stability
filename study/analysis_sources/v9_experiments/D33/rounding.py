"""D33 supplementary arithmetic safety check, conditional on standard FP32 head operations."""
from exact import *
def enclose(p):
    # Exhaust the 16 conditional paths with outward enclosing FP32 voltage intervals.
    # Every candidate has a state in the assigned interval, but internal gaps may be filled.
    # The FP32 leak and current addition are both monotone; a saturated FMA also lies
    # between analogously evaluated endpoints in this range of currents.
    cap=np.nextafter(np.float32(1),np.float32(0))
    lo=np.full_like(p[:,0],5,dtype=np.uint8)
    hi=np.zeros_like(lo)
    def rec(k,n,L,H,valid):
        if k==4:
            np.minimum(lo,n,out=lo,where=valid)
            np.maximum(hi,n,out=hi,where=valid)
            return
        lower=L*np.float32(.5)+p[:,k]
        upper=H*np.float32(.5)+p[:,k]
        assert lower.dtype==upper.dtype==np.float32
        valid_zero=valid&(lower<1)
        valid_one=valid&(upper>=1)
        if valid_zero.any():rec(k+1,n,lower,np.minimum(upper,cap),valid_zero)
        if valid_one.any():rec(k+1,n+1,np.maximum(lower,np.float32(1))-np.float32(1),upper-np.float32(1),valid_one)
    rec(0,0,np.float32(0),cap,True)
    assert np.all(lo<=hi)
    def actual(v):
        n=0
        for w in range(4):
            v=v*np.float32(.5)+p[:,w]
            spike=(v>=1)
            n=n+spike.astype(np.uint8)
            v=v-spike.astype(np.float32)
        return n
    a=actual(np.float32(0))
    b=actual(cap)
    assert np.all((lo<=a)&(lo<=b)&(hi>=b)&(hi>=a))
    return lo,hi,((lo==a)&(hi==b))
def run_fp(prefix):
    path=Path(prefix)
    z=np.load(path/'reset.npz')
    cur=np.load(path/'cur.npy',mmap_mode='r')
    ref=z['logits'].argmax(1)
    A,Q=coefficients(z)
    base=np.load(path/'ideal.npz')
    start=time.perf_counter()
    lo=np.empty((len(cur),2048),dtype='B')
    hi=np.empty_like(lo)
    not_tight=0
    for j in range(0,len(cur),128):
        sl=slice(j,j+128)
        lo[sl],hi[sl],equal=enclose(cur[sl])
        not_tight+=int((~equal).sum())
        if j%1280==0:print(prefix,j,time.perf_counter()-start,flush=True)
    # Exact unsigned operation sum. Pooling & division by 4 use exact powers of two.
    # Each multiplicative term experiences <= 512 operations through a 512-way dot,
    # 2 more through a second dot, one subtraction, 3 temporal additions and a mean.
    # gamma(528) allows slack. Ordinary correctly-rounded FP32 +,* or FMA, no
    # TF32 linear head, no subnormal readout operands, no overflow are assumed.
    ee,ie,ei=[np.array([[Fraction(float(y)) for y in row] for row in z[v]],dtype=object) for v in ('ee','ie','ei')]
    P=ee+ei@ie
    assert all((x*Q).denominator==1 for x in P.ravel())
    P=np.array([[int(x*Q) for x in row] for row in P],dtype=object)
    count=hi.reshape(len(cur),512,4).sum(2,dtype=np.int64)
    abs_sum=exactdot(count,P)
    rivals=abs_sum+abs_sum[np.arange(len(cur)),ref,None]
    result=ideal(lo,hi,ref,A,Q)
    margins=np.array([[int(x) for x in row] for row in result['exact_margins']],dtype=object)
    lower=margins*((1<<24)-528)-528*rivals
    safe=(lower.min(1)>0)
    neg=~base['guaranteed']
    missed=(~safe)&~neg
    np.savez_compressed(path/'rounding.npz',safe=safe,missed=np.flatnonzero(missed),counts_lo=lo,counts_hi=hi,
        least_lower=lower.min(1).astype('d')/((2**24-528)*16*Q),robust=base['guaranteed'])
    report=dict(prefix=prefix,n=len(ref),guaranteed=int(safe.sum()),ideal_guarantees_lost_to_rounding_guard=int(missed.sum()),
        ideal_negative_also_safe=int((safe&neg).sum()),neurons_diff_min=int((lo!=base['low']).sum()),
        neurons_diff_max=int((hi!=base['high']).sum()),not_endpoint_tight=not_tight,
        ids_lost=np.flatnonzero(missed).tolist(),elapsed=time.perf_counter()-start)
    (path/'rounding.json').write_text(json.dumps(report,indent=2))
    print(report,flush=True)
if __name__=='__main__':
    for k in ('tf','fp'):run_fp(k)
