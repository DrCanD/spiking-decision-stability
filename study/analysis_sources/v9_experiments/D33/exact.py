"""D33 integer-only recurrence, independent exhaust of all four-bit paths and exact margins."""
import os,sys,time,hashlib,json
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
from fractions import Fraction
import numpy as np
D=1<<50
M=1<<62
def thresholds(p):
    # p is [N,4,H] of frozen FP32 currents.
    raw=p.astype('d')*D
    b=raw.astype(np.int64)
    assert np.array_equal(b,raw) and np.abs(p).max()<100
    # Prove that within integer range +/-2^62 no overflow is possible.
    cut=[]; a=0
    for i in range(4):
        a=a+b[:,i]*(2<<i)
        cut.append((2<<i)*D-a)
    L=np.full((5,len(p),p.shape[-1]),M,np.int64)
    U=np.full_like(L,-M)
    cover=np.zeros_like(L[0],dtype=np.uint64)
    for word in range(16):
        lo=-M;hi=M
        for j in range(4):
            t=cut[j]+(word%(1<<j))*2*D
            if word>>j&1:lo=np.maximum(lo,t)
            else:hi=np.minimum(hi,t)
        n=word.bit_count()
        ok=lo<hi
        np.minimum(lo,L[n],out=L[n],where=ok)
        np.maximum(hi,U[n],out=U[n],where=ok)
        cover+=np.where(ok,hi-lo,0).astype(np.uint64)
    assert np.all(cover==2*M)
    # At every transition, highest excluded upper edge below k agrees exactly with
    # lowest included lower edge above k. The intervals partition and are monotone.
    threshold=np.minimum.accumulate(L[::-1])[::-1][1:]
    assert np.array_equal(threshold,np.maximum.accumulate(U,axis=0)[:-1])
    assert (abs(threshold)<M).all()
    # Independent explicit LIF recurrence as a scaled integer at each time.
    def run(v):
        n=0
        for j in range(4):
            k=(2<<j)
            v=v+b[:,j]*k
            z=v>=D*k
            v=v-z.astype(np.int64)*(D*k)
            n=n+z.astype('B')
        return n
    lo=run(0);hi=run(D-1)
    assert np.array_equal(lo,(threshold<=0).sum(0))
    assert np.array_equal(hi,(threshold<D).sum(0))
    return lo,hi,threshold.transpose(1,0,2)
def coefficients(z):
    ee,ie,ei=[np.array([[Fraction(float(y)) for y in row] for row in z[v]],dtype=object) for v in ('ee','ie','ei')]
    B=ee-ei@ie
    Q=max(x.denominator for x in B.ravel())
    assert all((x*Q).denominator==1 for x in B.ravel())
    A=np.array([[int(x*Q) for x in row] for row in B],dtype=object)
    return A,Q
def exactdot(a,V):
    # Python integers hold exact high limbs. All dot products on 29-bit limbs are
    # int64 with at most 512 summands of magnitude below 2^33.
    assert np.min(a)>=0 and np.max(a)<=16
    assert max(abs(k) for k in V.ravel())<2**86
    u=2**29
    h=a@np.asarray(V//(u*u),dtype=np.int64).T
    m=a@np.asarray((V//u)%u,dtype=np.int64).T
    l=a@np.asarray(V%u,dtype=np.int64).T
    return (h.astype(object)*u+m.astype(object))*u+l.astype(object)
def ideal(lo,hi,r,A,Q):
    a=lo.reshape(-1,512,4).sum(2,dtype=np.int64)
    b=hi.reshape(-1,512,4).sum(2,dtype=np.int64)
    base=exactdot(a,A)
    mat=base[np.arange(len(a)),r,None]-base
    for c in range(10):
        i=(r==c)
        if not i.any():continue
        delta=A[c]-A
        mat[i]+=exactdot(b[i]-a[i],np.minimum(0,delta))
    mat[np.arange(len(a)),r]=2**115
    rival=mat.argmin(1)
    least=mat.min(1)
    smaller=np.arange(10)[None,:]<r[:,None]
    bad=((mat<0)|((mat==0)&smaller)).any(1)
    assert ((least<0)|((least==0)&(rival<r))==bad).all()
    high=A[r]<A[rival]
    z=(a+(b-a)*high)
    cand=exactdot(z,A)
    assert np.array_equal(cand.argmax(1)!=r,bad)
    return dict(low=lo,high=hi,ref=r,ideal_ref=base.argmax(1),scores=base.astype('d')/(16*Q),
                candidate=cand.argmax(1),exact_margins=mat.astype('U39'),rival=rival,worst=least.astype('d')/(16*Q),
                guaranteed=~bad,upper_mask=high,A=A.astype('U36'),scale_bits=Q.bit_length()-1)
def run(prefix):
    start=time.perf_counter()
    path=Path(prefix)
    z=np.load(path/'reset.npz')
    cur=np.load(path/'cur.npy',mmap_mode='r')
    spikes=np.load(path/'spikes.npy',mmap_mode='r')
    r=z['logits'].argmax(1)
    A,Q=coefficients(z)
    lo=np.empty((len(cur),2048),dtype='B');hi=np.empty_like(lo)
    t=np.lib.format.open_memmap(path/'thresholds.npy',mode='w+',shape=(len(cur),4,2048),dtype=np.int64)
    for i in range(0,len(cur),64):
        sl=slice(i,i+64)
        lo[sl],hi[sl],t[sl]=thresholds(cur[sl])
        if i%1280==0:print(prefix,i,round(time.perf_counter()-start,2),flush=True)
    t.flush()
    info=ideal(lo,hi,r,A,Q)
    fp_counts=spikes.sum(1,dtype=np.uint8)
    np.savez_compressed(path/'ideal.npz',**info)
    report=dict(prefix=prefix,n=len(r),guaranteed=int(info['guaranteed'].sum()),negative=int((~info['guaranteed']).sum()),
        tie=int((info['worst']==0).sum()),scale_bits=info['scale_bits'],unit_min_count_diff_fp32=int((lo!=fp_counts).sum()),
        ideal_reset_class_diff_fp32=int((info['ideal_ref']!=r).sum()),count_increments=np.bincount((hi-lo).ravel()).tolist(),
        min_abs_margin=float(np.min(abs(info['worst']))),elapsed=time.perf_counter()-start)
    print(report,flush=True)
    (path/'ideal.json').write_text(json.dumps(report,indent=2))
if __name__=='__main__':
    for prefix in (sys.argv[1:] or ['tf','fp']):run(prefix)
