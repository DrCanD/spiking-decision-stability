"""Replace voltage and threshold comparisons by exact order statistics, including ties."""
from partition import *
from fractions import Fraction
D=1<<50;Q=1<<40;B=8192
def recover_weights():
    a=np.load(src/'tf'/'reset.npz')
    ee,ie,ei=[np.array([[Fraction(float(y)) for y in row] for row in a[k]],dtype=object) for k in ('ee','ie','ei')]
    delta=ee-ei@ie
    R=np.array([[round(v*Q) for v in row] for row in delta],dtype=np.int64)
    ideal=np.load(src/'tf'/'ideal.npz')
    expected=np.array([[int(v) for v in row] for row in ideal['A']],dtype=object)
    assert np.array_equal(expected,delta*(1<<int(ideal['scale_bits'])))
    assert int(np.abs(R).sum(1).max())*16<1<<51
    return R,expected,int(ideal['scale_bits'])
def compress():
    t0=time.perf_counter()
    sources=['grid_pc/tf_raw.npz','tf/v.npy','tf/thresholds.npy','tf/reset.npz','tf/ideal.npz','tf/cur.npy']
    hashes={k:verify_source(src/k) for k in sources}
    pp=here/'partitions.npz'
    assert sha(pp)==json.loads((here/'partitions.json').read_text())['partitions']
    receipt=dict(start=stamp(),protocol=sha(here/'PROTOCOL.md'),sources=hashes,source_audit=sha(src/'audit_sha256.json'),
            code=sha(here/'compress.py'),partitions=sha(pp))
    z=np.load(src/'grid_pc/tf_raw.npz')
    p,y=z['predecessors'],z['targets']
    assert np.array_equal(p,np.load(pp)['ids']) and np.array_equal(np.r_[p,y],np.random.default_rng(97000).permutation(10000))
    assert not len(z['ambiguous'])
    reset=np.load(src/'tf'/'reset.npz')
    assert np.array_equal(reset['logits'][y].argmax(1),z['ref']) and np.array_equal(reset['label'][y],z['labels'])
    R,_,bits=recover_weights()
    v=np.load(src/'tf'/'v.npy',mmap_mode='r')[p]
    u=np.floor(v.astype('d')*D).astype('int64')
    t=np.load(src/'tf'/'thresholds.npy',mmap_mode='r')[y]
    assert t.shape==(n,4,2048)
    assert np.all(t[:,1:]>=t[:,:-1])
    print(stamp(),'rank compression',flush=True)
    ts=time.perf_counter()
    ur=np.empty_like(u,dtype='int16');tr=np.empty_like(t,dtype='int16')
    for j in range(2048):
        x=u[:,j];a=np.sort(x);b=t[:,:,j]
        vr=np.searchsorted(a,x,side='left');kr=np.searchsorted(a,b,side='left')
        assert np.array_equal(a[vr],x)
        assert ((kr==n)|(a[np.minimum(n-1,kr)]>=b)).all()
        assert ((kr==0)|(a[kr-1]<b)).all()
        ur[:,j]=vr;tr[:,:,j]=kr
    receipt.update(scale_bits=bits,rank_seconds=time.perf_counter()-ts,offgrid_voltages=int((u!=v.astype('d')*D).sum()))
    file=here/'ranks.npz'
    with file.open('xb') as out:np.savez(out,V=ur,T=tr,R=R,ref=z['ref'],y=y,p=p)
    receipt.update(ranks=sha(file),end=stamp(),elapsed=time.perf_counter()-t0)
    write(here/'ranks.json',receipt)
    print(stamp(),'compressed',receipt['elapsed'])
if __name__=='__main__':compress()
