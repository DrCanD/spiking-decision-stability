"""Pure Python integer prefixes and NumPy direct spike-train enumeration.
No calls to the timing DLL. Test all four SSC reversals and one SHD
example per network. For selected rows find the smallest number of counters
that must be changed to defeat the centre at fixed counts.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[key]='1'
import numpy as np
import json,sys
from fractions import Fraction as F
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]/'03_Deneyler/D25'
OUT=HERE/'examples'
OUT.mkdir(exist_ok=True)
Q=2**48

def prefix(row):
    whole=[]; rem=[]; s=0
    for p in row:
        num,den=float(p).as_integer_ratio()
        s+=num*(2**1074//den)
        q,r=divmod(s,2**1074)
        whole.append(q);rem.append(r)
    return np.asarray(whole),rem

def trains(row):
    # Enumerate every unconstrained prefix cell first, then reject rows
    # using the actual sum of the reconstructed event train.
    whole,rem=prefix(row); T=len(whole)
    keys=sorted(set(rem+[0,2**1073,2**1074]),reverse=True)
    it={k:i for i,k in enumerate(keys)}
    ranks=np.asarray([it[r] for r in rem])
    codes=np.arange(T+1)
    cuts=np.r_[it[2**1074],ranks]
    counts=whole[None,:]+(ranks[None,:]<=cuts[:,None])
    z=np.diff(counts,axis=1,prepend=0)
    h=np.diff(whole+(ranks<=it[2**1073]),prepend=0)
    valid=(z.sum(1)==h.sum())&(cuts!=it[0])
    assert np.all((z[valid]>=0)&(z[valid]<=1)) and (h==z[valid]).all(1).any()
    return z,h,valid

def verify(name,a,x,idx):
    row=int(x['row'][idx]);rec=int(x['id'][idx]);w=int(x['center'][idx])
    p=np.load(ROOT/name/'p_last.npy',mmap_mode='r')[row].T
    H,T=p.shape
    W,q,bias=a['W'],a['q'],a['bias']; C=len(bias)
    b=np.array([round(Q*F(float(bb))*sum(F(float(qq)) for qq in col)) for bb,col in zip(bias,q.T)],np.int64)
    g=np.rint((q[None,:,:]*W.T[:,None,:])*Q).astype(np.int64)
    gain=np.empty((H,C),np.int64);codes=np.empty((H,C),np.int16)
    zs=np.empty((H,T),np.int64);h=np.empty_like(zs)
    chosen=x['code'][idx]
    for i in range(H):
        z,h[i],valid=trains(p[i]); code=int(chosen[i]); assert valid[code]
        zs[i]=z[code]
        scores=z[valid]@g[i]
        values=scores[:,w,None]-scores
        baseline=h[i]@g[i]
        gain[i]=baseline[w]-baseline-values.min(0)
        codes[i]=np.flatnonzero(valid)[values.argmin(0)]
    assert (gain>=0).all() and (zs.sum(1)==h.sum(1)).all()
    score0=np.einsum('ht,htc->c',h,g)+b
    score1=np.einsum('ht,htc->c',zs,g)+b
    assert np.array_equal(score0,x['original'][idx]) and np.array_equal(score1,x['replay'][idx])
    v=score0[w]-score0-gain.sum(0)
    v[w]=np.iinfo(np.int64).max
    assert np.array_equal(v,x['val'][idx])
    order=np.argsort(-gain,axis=0,kind='stable')
    remaining=score0[w]-score0-np.take_along_axis(gain,order,axis=0).cumsum(0)
    remaining[:,w]=np.iinfo(np.int64).max
    r=int(x['radius'])
    K=int(np.flatnonzero((remaining< -r).any(1))[0]+1)
    previous=remaining[K-2].min() if K>1 else np.partition(score0,-2)[-1]-np.partition(score0,-2)[-2]
    assert previous>r
    rival=int(remaining[K-1].argmin())
    selected=order[:K,rival]
    z=h.copy();sparse=np.full(H,-1,dtype=np.int16)
    for i in selected:
        candidates,_,valid=trains(p[i])
        code=codes[i,rival]
        assert valid[code]
        z[i]=candidates[code];sparse[i]=code
    assert np.array_equal(z.sum(1),h.sum(1)) and (z!=h).any(1).sum()==K
    sw=np.einsum('ht,htc->c',z,g)+b
    assert sw[w]-sw[rival]==remaining[K-1,rival] and sw.argmax()!=w
    def fp(events):return ((events.T@W.T+bias)*q).sum(0)
    assert np.max(abs(fp(h)-score0/Q))<r/Q and np.max(abs(fp(z)-sw/Q))<r/Q
    assert np.max(abs(fp(zs)-score1/Q))<r/Q
    moved=int(np.count_nonzero(h!=z)//2);total=int(h.sum())
    target=int(sw.argmax())
    gap=np.partition(score0,-2)[-1]-np.partition(score0,-2)[-2]
    result=dict(name=name,id=rec,source_row=row,label=int(x['label'][idx]),speaker=str(x['speaker'][idx].astype(str)),
                mf=int(x['mf'][idx]),center=w,full_replay=int(score1.argmax()),worst_margin=float(v.min()/Q),
                full_replay_moved_events=int(np.count_nonzero(h!=zs)//2),full_replay_changed_neurons=int((h!=zs).any(1).sum()),
                sparse_replay=target,center_margin=float(gap/Q),sparse_initial_lead=float((score0[w]-score0[target])/Q),
                sparse_final_lead=float((sw[w]-sw[target])/Q),smallest_margin_at_one_fewer=float(previous/Q),
                floor_moved_neurons=K,neurons=H,percent_neurons=100*K/H,moved_events=moved,total_events=total,
                percent_events=100*moved/total,margin_loss_per_moved_event=float(((score0[w]-score0[target])-(sw[w]-sw[target]))/Q/moved))
    np.savez_compressed(OUT/(name+'_'+str(rec)+'.npz'),center=h.astype('B'),witness=z.astype('B'),counter_code=sparse,
                        center_score=fp(h),witness_score=fp(z),counter_index=selected,minimum_margin_by_K=remaining.min(1),Q=Q)
    return result
if __name__=='__main__':
    results=[]
    for name in ['SHD_71001','SHD_42','SHD_123','SHD_999','SSC_42_full','SSC_123_full','SSC_999_full']:
        a=np.load(ROOT/name/'readout.npz');x=dict(np.load(HERE/'adverse'/(name+'.npz')))
        hit=x['val'].min(1)<-int(x['radius'])
        if name=='SHD_71001':chosen=np.flatnonzero(x['id']==5)
        elif name.startswith('SHD'):chosen=np.flatnonzero(hit&(x['mf']==x['center'])&(x['center']==x['label']))[:1]
        else:chosen=np.flatnonzero(hit)
        for i in chosen:
            result=verify(name,a,x,i); results.append(result)
            print(result,flush=True)
    (OUT/'verified.json').write_text(json.dumps(results,indent=2))
