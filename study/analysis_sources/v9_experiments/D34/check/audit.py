"""D34 independent closed-box validation using CPU NumPy. Read-only D33 archives."""
import os,json,time,hashlib
for key in ('MKL_NUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
from pathlib import Path
import numpy as np
assert __debug__
HERE=Path(__file__).resolve().parent
D=HERE.parents[1]/'D33'
PINS=json.loads((D/'audit_sha256.json').read_bytes())
Q=1<<84
S=1<<50
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def checkfile(name):
    f=D/name
    assert sha(f)==PINS[name],name
    return f
def lean():
    p=D/'lean'
    cfg=json.loads((p/'lean.json').read_bytes())
    assert cfg['source_sha'].lower()==sha(p/'SignedLIF.lean')
    assert cfg['log_sha'].lower()==sha(p/'lean.log')
    assert '4.19.0' in cfg['lean']
    lines=(p/'lean.log').read_text(encoding='utf8')
    for k in ['lower_invariant','constant_readout','endpoint_min','endpoint_iff','class_test']:
        assert 'SignedLIF.'+k in lines
    assert all(f not in lines for f in ('sorryAx','error:','warning:'))
    return cfg['source_sha']
def series(n,b=128):
    for i in range(0,n,b):yield slice(i,min(i+b,n))
def coefficient(z):
    # Convert each nonnegative FP32 input to its exact dyadic numerator first.
    def as_integer(arr):
        assert np.isfinite(arr).all() and arr.min()>=0
        pairs=[float(r).as_integer_ratio() for r in arr.ravel()]
        scale=max(d for n,d in pairs)
        return np.array([n*(scale//d) for n,d in pairs],dtype=object).reshape(arr.shape),scale
    E,e=as_integer(z['ee'])
    I,i=as_integer(z['ie'])
    J,j=as_integer(z['ei'])
    q=max(e,i*j)
    X=E*(q//e);Y=(J@I)*(q//(i*j))
    def rescale(x):
        y=x*Q
        assert np.all(y%q==0)
        return y//q
    net=rescale(X-Y);mass=rescale(X+Y)
    assert np.any(net%2!=0)
    return net,mass
def dot(x,weight):
    # Signed 22-bit digits. All limb products fit in signed int64.
    assert x.shape[1]==512 and x.max()<=16 and x.min()>=0 and weight.shape==(10,512)
    a=np.ascontiguousarray(x,dtype='i8')
    w=weight.copy();v=np.zeros((len(a),10),object)
    for i in range(4):
        limb=np.asarray(np.sign(w)*(abs(w)%(1<<22)),dtype='i8')
        v+=(a@limb.T).astype(object)*(1<<(22*i))
        w=(w-limb)//(1<<22)
    assert np.all(w==0)
    return v
def voltage(x):
    v=x.astype(np.float64)*S
    assert np.max(abs(v))<=100*S
    n=v.astype(np.int64)
    assert np.array_equal(n.astype(np.float64),v)
    return n
def walk(current,start):
    v=voltage(start)
    ct=np.zeros(current[:,0].shape,'u1')
    for t in range(4):
        scale=2<<t
        v=v+voltage(current[:,t])*scale
        spike=v>=S*scale
        ct+=spike
        v=v-spike.astype(np.int64)*(scale*S)
    return ct
def fp32outer(current,low,high):
    # Cover every feasible branch of the rounded update. All arithmetic here
    # is binary32. Current addition and subtraction are monotone on each branch.
    # One extra representable value on either side of an update is harmless.
    below=np.nextafter(np.float32(1),np.float32(0))
    lower=np.full_like(current[:,0],5,dtype='u1')
    upper=np.zeros_like(lower)
    frontier=[(low,high,0,True)]
    for t in range(4):
        nxt=[]
        for a,b,k,mask in frontier:
            l=np.nextafter(np.float32(.5)*a+current[:,t],np.float32(-np.inf))
            u=np.nextafter(np.float32(.5)*b+current[:,t],np.float32(np.inf))
            assert l.dtype==u.dtype==np.float32
            zero=mask&(l<1)
            one=mask&(u>=1)
            if zero.any():
                nxt.append((l,np.minimum(u,below),k,zero))
            if one.any():
                left=np.nextafter(np.maximum(l,np.float32(1))-np.float32(1),np.float32(-np.inf))
                right=np.nextafter(u-np.float32(1),np.float32(np.inf))
                nxt.append((left,right,k+1,one))
        frontier=nxt
    for a,b,k,mask in frontier:
        np.minimum(lower,k,where=mask,out=lower)
        np.maximum(upper,k,where=mask,out=upper)
    assert np.all(lower<=upper)
    return lower,upper
def box_margins(low,high,w,r):
    # Compute positive and negative contributions for all nine rivals separately.
    lo=low.reshape(-1,512,4).sum(2,dtype=np.int64)
    hi=high.reshape(-1,512,4).sum(2,dtype=np.int64)
    assert np.all(lo<=hi)
    mat=np.zeros((len(r),10),object)
    for c in range(10):
        sel=r==c
        diff=w[c]-w
        mat[sel]=dot(lo[sel],np.maximum(diff,0))+dot(hi[sel],np.minimum(diff,0))
    assert np.all(mat[np.arange(len(r)),r]==0)
    mat[np.arange(len(r)),r]=1<<120
    valid=(mat>0)|((mat==0)&(r[:,None]<np.arange(10)))
    return mat,valid.all(1)
def run(mode):
    t0=time.perf_counter()
    def get(name):
        return np.load(checkfile(mode+'/'+name),allow_pickle=False,mmap_mode='r')
    p=get('cur.npy'); v=get('v.npy');z=get('spikes.npy');r=get('reset.npz')
    h=get('thresholds.npy');paired=get('paired_original.npz');raw=get('grid_full_raw.npz')
    order=np.random.default_rng(97000).permutation(10000)
    past=order[:5000];ids=order[5000:]
    assert np.array_equal(ids,paired['targets']) and np.array_equal(r['logits'][ids],paired['ref'])
    assert np.array_equal(r['label'][ids],paired['labels'])
    for k in [97001,97002,97003]:
        assert np.array_equal(past[np.random.default_rng(k).permutation(5000)],paired[f'id_{k}'])
    assert p.shape==(10000,4,2048) and v.shape==(10000,2048)
    assert p.dtype==v.dtype==np.float32 and np.isfinite(v).all()
    for part in series(10000):
        u=np.zeros_like(p[part,0])
        for j in range(4):
            y=u*np.float32(.5)+p[part,j]
            b=y>=1.
            assert np.array_equal(b,z[part,j])
            u=y-b.astype(np.float32)
        assert np.array_equal(v[part],u)
    prev=v[past]
    low=prev.min(0);high=prev.max(0)
    assert np.all(low<=high) and ((low<=prev)&(prev<=high)).all()
    # Scaled endpoint recurrence cannot reach signed int64 overflow.
    assert (100+30*(100+1))*S < 2**63
    w,mass=coefficient(r)
    truth=r['label'][ids];ref=r['logits'][ids].argmax(1)
    assert len(ref)==5000
    shape=(5000,2048)
    left,right,fp_left,fp_right=[np.zeros(shape,dtype='u1') for _ in range(4)]
    reset=np.zeros_like(left)
    print(mode,'archive and reset checks',round(time.perf_counter()-t0,2),flush=True)
    for part in series(len(ids)):
        c=p[ids[part]]
        left[part]=walk(c,low)
        right[part]=walk(c,high)
        reset[part]=walk(c,np.zeros_like(low))
        tr=h[ids[part]]
        assert np.array_equal(left[part],(tr<=voltage(low)).sum(1))
        assert np.array_equal(right[part],(tr<=voltage(high)).sum(1))
        fp_left[part],fp_right[part]=fp32outer(c,low,high)
    assert (left<=right).all()
    print(mode,'count checks',round(time.perf_counter()-t0,2),flush=True)
    labels=dot(reset.reshape(-1,512,4).sum(2),w).argmax(1)
    assert np.array_equal(labels,ref)
    margins,safe=box_margins(left,right,w,ref)
    rival=margins.argmin(1)
    witness_hi=w[ref]<w[rival]
    selected=np.repeat(witness_hi,4,axis=1)
    actual=np.zeros_like(left)
    for part in series(len(ids)):
        candidate=np.where(selected[part],high,low)
        actual[part]=walk(p[ids[part]],candidate)
    assert np.array_equal(actual,np.where(selected,right,left))
    scores=dot(actual.reshape(-1,512,4).sum(2),w)
    ix=np.arange(len(ids))
    assert np.array_equal(scores[ix,ref]-scores[ix,rival],margins.min(1))
    assert np.array_equal(scores.argmax(1)==ref,safe)
    fm,fp_ideal=box_margins(fp_left,fp_right,w,ref)
    mx=dot(fp_right.reshape(-1,512,4).sum(2),mass)
    envelope=fm*((1<<24)-528)-528*(mx+mx[ix,ref,None])
    guarded=envelope.min(1)>0
    assert np.all(~guarded|fp_ideal)
    idx=raw['id'];other=raw['previous']
    assert np.isin(idx,ids).all() and np.isin(other,past).all()
    assert len(np.unique(idx))==len(idx)
    found=np.isin(ids,idx)
    assert not np.any(found&safe) and not np.any(found&guarded)
    assert np.array_equal(raw['ref'],r['logits'][idx].argmax(1))
    assert np.array_equal(raw['scores'].argmax(1),raw['expected']) and np.all(raw['expected']!=raw['ref'])
    # Confirm the actual unspliced D33 predecessors under exact arithmetic as well.
    recovered=np.zeros((len(idx),2048),'u1')
    for part in series(len(idx)):
        recovered[part]=walk(p[idx[part]],v[other[part]])
    direct=dot(recovered.reshape(-1,512,4).sum(2),w).argmax(1)
    assert np.array_equal(direct,raw['expected'])
    margins[ix,ref]=0
    np.savez_compressed(HERE/(mode+'_audit.npz'),id=ids,previous=past,low=low,high=high,ref=ref,label=truth,
                        minimum_margin_numerators=margins.astype('U39'),safe=safe,fp32_sufficient=guarded,
                        exact_rival=rival,upper_channel=witness_hi,endpoint_winner=scores.argmax(1),
                        observed_whole_predecessor=found,low_counts=left,high_counts=right)
    info=dict(mode=mode,n=len(ids),rivals=len(ids)*9,real_states=len(prev),T=4,neurons=2048,
              global_min=float(low.min()),global_max=float(high.max()),width_over_one=int(((high-low)>1).sum()),
              min_width=float((high-low).min()),max_width=float((high-low).max()),
              contains_zero=bool(np.all((low<=0)&(high>=0))),max_count_spread=int((right-left).max()),
              exact_preserved=int(safe.sum()),selected_reversals=int((~safe).sum()),ties=int(((margins==0).sum()-len(ids))),
              conditional_fp32_preserved=int(guarded.sum()),ideal_without_fp_guard=int((safe&~guarded).sum()),
              real_witnesses=len(idx),real_witnesses_in_box=int((found&~safe).sum()),
              extra_box_only=int((~found&~safe).sum()),whole_predecessor_stable=int((~found).sum()),
              correct_reset=int((ref==truth).sum()),correct_preserved=int(((ref==truth)&safe).sum()),
              head_scale_bits=84,denominator='16 * 2^84',lean=lean(),seconds=time.perf_counter()-t0)
    (HERE/(mode+'_audit.json')).write_text(json.dumps(info,indent=2))
    print(info,flush=True)
if __name__=='__main__':
    lean()
    for mode in ['tf','fp']:run(mode)

