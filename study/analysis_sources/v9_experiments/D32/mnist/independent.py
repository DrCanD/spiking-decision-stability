"""A separate NumPy/Python integer reference on a fixed panel. Does not import the solver."""
from pathlib import Path
from fractions import Fraction
import sys,json,numpy as np,time,hashlib
HERE=Path(__file__).resolve().parent
EXT=HERE.parents[1]/'external'
H=128;T=32;D=1<<51;Q=1<<42;R=T*H+1
def file(p):return dict(np.load(p,allow_pickle=False))
def check(name):
    t0=time.perf_counter()
    c=HERE/'main'/name;a=c/'analysis'
    inp=file(HERE/'portable/frozen.npz')
    init=file(c/'observed.npz')
    # Fixed boundary and uniformly spaced rows. Pilot used a different panel.
    j=np.unique(np.r_[0,1,99,100,299,300,4999,np.linspace(0,4999,13,dtype='int32')])
    w=inp[name+'_w3'].astype('d')
    scale=inp[name+'_s21'].astype('d').reshape(-1)
    g=np.repeat(w*scale/4,4,axis=1)
    bias=inp[name+'_b3'].astype('d')*T
    # Binary64 represents products of two binary32 scalars and powers of two exactly.
    L=max(float(u).as_integer_ratio()[1] for u in np.r_[g.ravel(),bias.ravel()])
    a0=np.array([[int(Fraction(float(q))*L) for q in row] for row in g],dtype=object)
    b0=np.array([int(Fraction(float(q))*L) for q in bias],dtype=object)
    assert all(Fraction(int(a0[k,l]),L)==Fraction(float(g[k,l])) for k in range(10) for l in range(H))
    cases=0;exp=0;highest=0;minimum=1e9
    for mode in [1,2,3]:
        v=file(a/f'mode{mode}.npz')
        n,k=len(j),len(v['prior'])
        s=n*k
        ids=v['ids'][j]
        w0=np.repeat(v['reference'][j],k)
        if mode==1:
            p0=np.load(EXT/name/'signed.npy',mmap_mode='r')[ids].reshape(n,T,H)
            p=np.repeat(p0,k,axis=0)
        else:
            p=np.load(c/f'p{mode}.npy',mmap_mode='r')[j].reshape(s,T,H)
        currents=(p.astype('d')*D).astype('int64')
        assert np.array_equal(currents.astype('d')/D,p)
        raw=np.floor(init['previous_u'].astype('d')*D).astype('int64')
        off=np.tile(raw,(n,1))
        # Direct signed voltage update, subtract at most one threshold per tick.
        volts=np.stack((off,np.zeros_like(off),np.full_like(off,D-1)))
        counts=np.zeros_like(volts)
        for t in range(T):
            volts+=currents[None,:,t,:]
            spike=volts>=D
            counts+=spike
            volts-=D*spike
        for level,key in enumerate(['m_lo','h_lo','h_hi']):
            assert np.array_equal(counts[level],v[key][j].reshape(s,H))
        assert np.array_equal(counts[0],v['m_hi'][j].reshape(s,H))
        for family in ('m','h'):
            exact=np.zeros(s,dtype=object)
            for label in range(10):
                ii=np.flatnonzero(w0==label)
                if not len(ii):continue
                d=a0[label]-a0
                if family=='m':q=counts[0,ii].astype(object)@d.T
                else:
                    lower=np.maximum(d,0);upper=np.minimum(d,0)
                    q=counts[1,ii].astype(object)@lower.T + counts[2,ii].astype(object)@upper.T
                q+=b0[label]-b0
                q[:,label]=1<<200
                exact[ii]=q.min(1)
            est=v[family+'l'][j].ravel().astype(object)
            assert np.array_equal(v[family+'l'][j],v[family+'u'][j])
            diff=np.abs(exact*Q-est*L)
            assert all(x<=R*L for x in diff)
            highest=max(highest,float(max(diff)/L))
            minimum=min(minimum,float(min(abs(exact))/L))
            assert np.all((exact<0)==(est< -R)) and np.all((exact>0)==(est>R))
            cases+=s;exp+=s*9
    rec=dict(model=name,zero_based_target_rows=j.tolist(),raw_and_endpoint_count_entries=3*3*len(j)*k*H,margin_cases=cases,
                rival_comparisons=exp,rational_coefficient_denominator=L,Q=Q,worst_rounding_in_units=highest,allowed_in_units=R,
                closest_exact_absolute_margin=minimum,seconds=time.perf_counter()-t0,
                code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with (a/'independent.json').open('x') as f:json.dump(rec,f,indent=2)
    print(rec)
if __name__=='__main__':
    for name in sys.argv[1:]:check(name)
