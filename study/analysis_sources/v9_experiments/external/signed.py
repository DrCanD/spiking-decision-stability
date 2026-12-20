"""Exact IF integer thresholds at endpoints, signed arbitrary currents for last 128 readout-active units."""
from cnn import *
T=32;H=128;Q=1<<42;D=1<<51
def scale(net):
    w,b=net.fc
    s=net.scale[2][1].reshape(-1).double().numpy()
    G=np.repeat(w.double().numpy()*s[None,:]/4,4,axis=1)
    A=np.rint(Q*G).astype(np.int64)
    B=np.rint(Q*b.double().numpy()*T).astype(np.int64)
    assert max(T*sum(map(int,abs(row)))+abs(int(t)) for row,t in zip(A,B))<2**61
    # Products of two binary32 numbers are exact in binary64. Quantization to 1/Q costs <=1/(2Q).
    return A,B
def endpoints(P):
    # N_t = N_{t-1} + 1{ V0 + sum_{s<=t} x_s >= N_{t-1}+1 }.
    # Integer scaled inputs imply floor(S+u) changes only at multiples of 1/D.
    assert np.isfinite(P).all() and np.max(abs(P))<4
    U=(P.astype(np.float64)*D).astype(np.int64)
    assert np.all(U.astype(np.float64)/D==P)
    S=U.cumsum(1)
    cnt=np.zeros((len(S),3,H),np.int64)
    offsets=np.array([0,D//2,D-1],dtype=np.int64)[None,:,None]
    for t in range(T):
        cnt+=(S[:,t,None,:]+offsets >= (cnt+1)*D)
    assert np.all(cnt[:,0]<=cnt[:,1]) and np.all(cnt[:,1]<=cnt[:,2])
    assert np.max(cnt[:,2]-cnt[:,0])<=1
    return cnt
def affine(A,B,c):return c@A.T+B
def scores(net,P,u):
    # Actual float32 tail and FP32 summation (not the ideal affine arithmetic).
    scale=net.scale[2][1]
    current=torch.from_numpy(P)
    v=torch.from_numpy(np.ascontiguousarray(u)).reshape(-1,32,2,2)
    out=None
    for t in range(T):
        v=v+current[:,t].reshape(-1,32,2,2)
        z=(v>=1).float();v=v-z
        r=F.linear(F.avg_pool2d(z*scale,2).flatten(1),*net.fc)
        out=r if t==0 else out+r
    return out.numpy()
def run(name):
    t0=time.perf_counter();d=HERE/name;net=Net(name)
    base=np.load(d/'base.npz');w=base['ann'];c=base['reset'].argmax(1)
    ci=0 if not net.u else 1
    signed=np.load(d/'signed.npy',mmap_mode='r')
    assert signed.shape==(10000,32,32,2,2)
    A,B=scale(net);N=len(signed);I=np.arange(N)
    cnt=np.empty((N,3,H),np.int64)
    outside=0
    for j in range(0,N,250):
        sl=slice(j,j+250);p=signed[sl].reshape(-1,T,H)
        outside+=int(((p<0)|(p>1)).sum())
        cnt[sl]=endpoints(p)
    lo,mid,hi=cnt.transpose(1,0,2)
    y0=affine(A,B,cnt[:,ci])
    radius=T*H+1
    decision=y0.argmax(1)
    overall=dict(n=N,network=name,current_outside=outside,total=T*H*N,
                 ideal_reset_vs_fp32=int((decision!=c).sum()),int_scale=Q,input_scale=D,radius=radius/Q)
    hi32=np.nextafter(np.float32(1.),np.float32(0.))
    for label,ref in [('ann',w),('reset',c)]:
        m=np.empty((N,10),'int64')
        for j in range(10):
            coeff=A[ref]-A[j]
            m[:,j]=np.sum(coeff*np.where(coeff<0,hi,lo),1)+(B[ref]-B[j])
        m[I,ref]=np.iinfo(np.int64).max
        target=m.argmin(1);bound=m[I,target]
        upper=(A[ref]-A[target])<0
        exact=affine(A,B,np.where(upper,hi,lo))
        assert np.array_equal(exact[I,ref]-exact[I,target],bound)
        neg=bound < -radius; pos=bound>radius
        assert not np.any(neg&pos)
        # Test a representable witness in actual FP32 independently.
        found=np.zeros(N,bool)
        realscore=np.full((N,10),np.nan)
        ii=np.flatnonzero(neg)
        for k in range(0,len(ii),200):
            ix=ii[k:k+200];u=np.where(upper[ix],hi32,np.float32(0))
            realscore[ix]=scores(net,signed[ix],u)
            found[ix]=realscore[ix].argmax(1)!=ref[ix]
        np.savez(d/('cert_'+label+'.npz'),reference=ref,lower=bound,radius=radius,Q=Q,negative=neg,
                 positive=pos,rival=target,upper=upper,fp32_checked=found,witness_scores=exact,fp32_scores=realscore)
        report=dict(positive=int(pos.sum()),negative=int(neg.sum()),unknown=int((~(pos|neg)).sum()),
                    nearest_sign=float(np.min(abs(bound))/Q),negative_with_fp32_witness=int(found.sum()),
                    preserved_but_negative=int(((w==c)&neg).sum()),robust_wrong=int(((ref!=base['label'])&pos).sum()))
        overall[label]=report
    np.savez(d/'endpoint_counts.npz',count=cnt.astype('B'),reset_class=decision)
    overall['time_s']=time.perf_counter()-t0
    print(overall,flush=True)
    (d/'signed.json').write_text(json.dumps(overall,indent=2))
if __name__=='__main__':
    torch.set_num_threads(1)
    for name in ('ltb','robust'):run(name)
