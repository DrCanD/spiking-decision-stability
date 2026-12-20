"""Check against raw signed recurrences and integer exact coefficients. No model calls."""
from compress import *
import csv

def verify():
    t0=time.perf_counter()
    out=here/'local'
    tree=np.load(here/'partitions.npz')
    study=np.load(here/'ranks.npz')
    table=np.load(src/'grid_pc'/'tf_raw.npz')
    joint=here.parent/'box'/'tf'/'box.npz'
    ext=np.load(joint)
    previous=table['predecessors'];targets=table['targets'];ref=table['ref']
    u=np.load(src/'tf'/'v.npy',mmap_mode='r')[previous]
    raw=np.load(src/'tf'/'cur.npy',mmap_mode='r')
    assert np.array_equal(previous,ext['prior']) and np.array_equal(targets,ext['target']) and np.array_equal(ref,ext['ref'])
    assert np.array_equal(u.min(0),ext['raw_min']) and np.array_equal(u.max(0),ext['raw_max'])
    assert np.array_equal(study['ref'],ref)
    R,A,bits=recover_weights()
    shift=1<<(bits-40)
    assert np.array_equal(study['R'],R)
    base=np.load(out/'pca_0.npy')[:,0]
    exact_raw=np.array([[int(x) for x in row] for row in ext['exact_margins']],dtype=object)
    exact_min=np.array([min(c for k,c in enumerate(row) if k!=w) for row,w in zip(exact_raw,ref)],dtype=object)
    assert np.max(abs(base.astype(object)*shift-exact_min))<=B*shift
    assert np.array_equal(base>B,ext['guaranteed'])
    assert np.array_equal((table['classes']!=ref[:,None]).any(1),ext['grid_changed'])
    finite=table['margin']*Q*16
    assert np.array_equal(finite,finite.astype(np.int64))
    ti=np.array([0,2500,4999])
    z=raw[targets[ti]].astype('d')*D
    b=z.astype(np.int64)
    assert np.array_equal(z,b) and np.abs(b).max()<100*D
    def counts(x):
        v=np.broadcast_to(x.astype('d')*D,(len(ti),2048)).astype('int64')
        assert (np.abs(v)<100*D).all()
        c=np.zeros_like(v)
        for j in range(4):
            step=2<<j
            v+=step*b[:,j]
            s=v>=D*step
            c+=s
            v-=D*step*s
        return c
    rows=[]; pilot=smoke=0
    for scheme in ('pca','random'):
        order=tree[scheme]
        for h,a in levels():
            file=out/f'{scheme}_{h}.npy'
            m=np.load(file)
            assert not (np.abs(m)<=B).any()
            assert (m.min(1)<=finite).all()
            assert np.array_equal(m[:100],np.load(here/'smoke'/file.name))
            smoke+=m[:100].size
            if h<=5:
                assert np.array_equal(m[:100],np.load(here/'pilot'/file.name))
                pilot+=m[:100].size
            for j in np.unique([0,(len(a)-1)//2,len(a)-2]):
                members=order[a[j]:a[j+1]]
                lo=u[members].min(0);hi=u[members].max(0)
                c=counts(lo);d=counts(hi)
                for ep,x in [(c,members),(d,members)]:
                    v=study['V'][x]
                    endpoint=v.min(0) if ep is c else v.max(0)
                    assert np.array_equal(ep,(endpoint>=study['T'][ti]).sum(1))
                L=c.reshape(len(ti),512,4).sum(2);H=d.reshape(len(ti),512,4).sum(2)
                for q,k in enumerate(ti):
                    r=ref[k]
                    delta=R[r]-R
                    approx=((np.where(delta>=0,L[q],H[q]))*delta).sum(1)
                    nominal=A[r]-A
                    exact=(np.where(nominal>=0,L[q],H[q])*nominal).sum(1)
                    error=max(abs(exact-approx.astype(object)*shift))
                    assert error<=B*shift
                    assert m[k,j]==min(np.delete(approx,r))
                    val=min(np.delete(exact,r))
                    assert (val>0)==(m[k,j]>B)
                    rows.append(dict(scheme=scheme,depth=h,group=j,target=targets[k],approx=m[k,j],exact_numer=val,scale_bits=bits,
                                     max_rounded_error=error/shift))
    with (here/'checks.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    info=dict(code=sha(here/'audit.py'),box=sha(joint),global_matching=len(base),cpu_gpu_first_100=pilot,
            gpu_smoke_main=smoke,distinct_checks=len(rows),rival_checks=9*len(rows),max_error=sum([max(e['max_rounded_error'] for e in rows)]),
            max_global_error=float(np.max(abs(base.astype(object)*shift-exact_min))/shift),allowance=B,
            seconds=time.perf_counter()-t0,end=stamp())
    write(here/'checks.json',info)
    print(info)
if __name__=='__main__':verify()
