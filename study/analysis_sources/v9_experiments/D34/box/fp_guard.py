"""D34 secondary numerical enclosure, extending the read-only D33 FP32 audit to the observed closed box."""
from box_exact import *
from fractions import Fraction
def enclose(p,v_min,v_max):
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
    rec(0,0,v_min,v_max,True)
    assert np.all(lo<=hi)
    def actual(v):
        n=0
        for w in range(4):
            v=v*np.float32(.5)+p[:,w]
            spike=(v>=1)
            n=n+spike.astype(np.uint8)
            v=v-spike.astype(np.float32)
        return n
    a=actual(v_min)
    b=actual(v_max)
    assert np.all((lo<=a)&(lo<=b)&(hi>=b)&(hi>=a))
    return lo,hi,((lo==a)&(hi==b))

def run(k):
    start=time.perf_counter()
    folder=base/k
    b=np.load(folder/'box.npz')
    z=np.load(old/k/'reset.npz')
    A,Q=coefficients(z)
    ref=b['ref']
    l,h=b['raw_min'],b['raw_max']
    cur=np.load(old/k/'cur.npy',mmap_mode='r')[b['target']]
    lo=np.empty((len(cur),2048),dtype='B')
    hi=np.empty_like(lo)
    non_tight=0
    for j in range(0,len(cur),128):
        sl=slice(j,j+128)
        lo[sl],hi[sl],tight=enclose(cur[sl],l,h)
        non_tight+=int((~tight).sum())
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

    actual=np.load(folder/'replays.npz')
    assert np.all((lo<=actual['counts'])&(actual['counts']<=hi))
    neg=~b['guaranteed']
    assert not (neg&safe).any()
    report=dict(k=k,n=len(ref),n_interval_not_tight=non_tight,covered=int(safe.sum()),
      lo_diff=int((lo!=b['low']).sum()),hi_diff=int((hi!=b['high']).sum()),
      verified_fp32_negative=int(((actual['logits'].argmax(1)!=ref)&neg).sum()),
      unresolved=int((~safe&~neg).sum()),unresolved_ids=b['target'][~safe&~neg].tolist(),elapsed=time.perf_counter()-start)
    print(report,flush=True)
    (folder/'guard.json').write_text(json.dumps(report,indent=2))
    np.savez_compressed(folder/'guard.npz',safe=safe,lower=lower.min(1).astype('d')/((2**24-528)*16*Q))
if __name__=='__main__':
    for k in ('tf','fp'):run(k)
