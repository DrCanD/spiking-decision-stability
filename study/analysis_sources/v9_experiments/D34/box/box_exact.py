"""D34. Closed empirical last-state box over raw voltages. No modification to D33."""
from pathlib import Path
import sys,json,time,hashlib,csv
sys.dont_write_bytecode=True
base=Path(__file__).resolve().parent
old=base.parents[1]/'D33'
sys.path.insert(0,str(old))
from exact import D,ideal,coefficients,exactdot
import numpy as np
def sha(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def verify(k):
    known=json.loads((old/'audit_sha256.json').read_text())
    files=['exact.py',k+'/reset.npz',k+'/v.npy',k+'/thresholds.npy',k+'/cur.npy','grid_pc/'+k+'_raw.npz']
    for p in files:assert sha(old/p)==known[p]
def direct(p,u):
    # All cuts lie on the D grid. Floor is exact for the signed >= tests.
    b=p.astype('d')*D
    q=b.astype(np.int64)
    assert np.array_equal(q,b) and np.max(np.abs(p))<100 and np.max(np.abs(u))<100
    v=np.floor(u.astype('d')*D).astype(np.int64)
    n=0
    for j in range(4):
        k=2<<j
        v=v+k*q[:,j]
        sp=(v>=k*D)
        n=n+sp.astype('B')
        v=v-sp.astype(np.int64)*(k*D)
    return n
def run(k,pilot):
    start=time.perf_counter()
    if not pilot:verify(k)
    g=np.load(old/'grid_pc'/(k+'_raw.npz'))
    assert not g['ambiguous'].size
    prior=g['predecessors']
    target=g['targets'][:100 if pilot else 5000]
    order=np.random.default_rng(97000).permutation(10000)
    assert np.array_equal(prior,order[:5000]) and np.array_equal(target,order[5000:5000+len(target)])
    v=np.load(old/k/'v.npy',mmap_mode='r')[prior]
    assert v.shape==(5000,2048) and np.isfinite(v).all()
    l=v.min(0);h=v.max(0)
    assert np.all((v>=l)&(v<=h))
    priormin=prior[v.argmin(0)]
    priormax=prior[v.argmax(0)]
    z=np.load(old/k/'reset.npz')
    r=z['logits'][target].argmax(1)
    assert np.array_equal(r,g['ref'][:len(r)])
    cur=np.load(old/k/'cur.npy',mmap_mode='r')
    thresholds=np.load(old/k/'thresholds.npy',mmap_mode='r')
    lo=np.empty((len(target),2048),dtype='B');hi=np.empty_like(lo)
    counts0=np.empty_like(lo)
    for j in range(0,len(target),64):
        sl=slice(j,j+64);idx=target[sl]
        p=cur[idx];t=thresholds[idx]
        assert (t[:,1:]>=t[:,:-1]).all()
        for u,a in ((l,lo),(h,hi)):
            a[sl]=direct(p,u)
            it=np.floor(u.astype('d')*D).astype(np.int64)
            assert np.array_equal(a[sl],(t<=it).sum(1))
        counts0[sl]=(t<=0).sum(1)
    assert (lo<=hi).all()
    A,Q=coefficients(z)
    reset=exactdot(counts0.reshape(len(r),512,4).sum(2,dtype=np.int64),A)
    assert np.array_equal(reset.argmax(1),r)
    res=ideal(lo,hi,r,A,Q)
    safe=res['guaranteed']
    cls=g['classes'][:len(r)]
    unstable=(cls!=r[:,None]).any(1)
    looser=~safe&~unstable
    bad=safe&unstable
    # The box's exact lowest reference margin cannot exceed the grid minimum,
    # allowing the 2^-40 fixed-point absolute error in the grid.
    grid_min=g['margin'][:len(r)]
    assert (res['worst']<=grid_min+8192/(16*2**40)+1e-13).all()
    assert not bad.any()
    neg=~safe
    diff=~safe&unstable
    n=int(len(r))
    measure=dict(mode=k,n=n,lower_global=float(l.min()),upper_global=float(h.max()),
        n_lower_negative=int((l<0).sum()),n_upper_ge_one=int((h>=1).sum()),
        n_intervals_contain_zero=int(((l<=0)&(h>=0)).sum()),n_fixed=int((l==h).sum()),
        n_distinct_lower_images=int(len(np.unique(priormin))),n_distinct_upper_images=int(len(np.unique(priormax))),
        scale_bits=Q.bit_length()-1,guaranteed=int(safe.sum()),box_negative=int(neg.sum()),ties=int((res['worst']==0).sum()),
        grid_unstable=int(unstable.sum()),grid_stable=int((~unstable).sum()),box_only=int(looser.sum()),both=int(diff.sum()),
        grid_change_pairs=int((cls!=r[:,None]).sum()),violation_targets=int(bad.sum()),
        violation_pairs=int((cls[safe]!=r[safe,None]).sum()),box_margin_min=float(res['worst'].min()),
        box_margin_median=float(np.median(res['worst'])),box_margin_max=float(res['worst'].max()),
        min_abs_margin=float(np.abs(res['worst']).min()),endpoint_scale_exact=bool(all(np.all((u.astype('d')*D)%1==0) for u in (l,h))),
        seconds=time.perf_counter()-start)
    print('PILOT' if pilot else 'FULL',measure,flush=True)
    if pilot:return
    directory=base/k;directory.mkdir(exist_ok=True)
    # The low-count endpoint is not the reference. Store its score under a specific name.
    res['lower_class']=res.pop('ideal_ref');res['lower_scores']=res.pop('scores')
    np.savez_compressed(directory/'box.npz',**res,prior=prior,target=target,labels=z['label'][target],
        raw_min=l,raw_max=h,minimum_image=priormin,maximum_image=priormax,
        grid_min=grid_min,grid_changed=unstable,grid_witness=prior[g['most_adverse'][:len(r)]])
    (directory/'box.json').write_text(json.dumps(measure,indent=2))
if __name__=='__main__':
    pilot='pilot' in sys.argv
    for k in (['tf'] if pilot else ['tf','fp']):run(k,pilot)
