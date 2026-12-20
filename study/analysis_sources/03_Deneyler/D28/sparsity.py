"""Minimum number of counters moved from 1/2 to defeat the reference decision.

Exact integer encoding of binary64 prefix sums. For every rival independently,
sort the attainable one-neuron drops and take the best subset of each size.
All phase choices are continuous on [0,1). No search over examples or labels.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import csv,json,time
import numpy as np
from events import ROOT, SRC, writer, sha

ONE=1<<1074
def thresholds(p):
    h,t=p.shape
    whole=np.empty((h,t),int)
    half=np.empty((h,t),int)
    idx=np.empty((h,t),int)
    valid=np.empty((h,t),bool)
    fracs=[]
    for i,x in enumerate(p):
        running=0
        f=[]
        for j,v in enumerate(x.tolist()):
            m,d=v.as_integer_ratio()
            running+=m<<(1075-d.bit_length())
            whole[i,j]=running>>1074
            f.append(running&(ONE-1))
            half[i,j]=int(f[-1]>=ONE//2)
        order=sorted(range(t),key=f.__getitem__,reverse=True)
        idx[i]=order
        valid[i]=[f[k]>0 and (j+1==t or f[k]!=f[order[j+1]]) for j,k in enumerate(order)]
        fracs.append(f)
    return whole,half,idx,valid,fracs

def evaluate():
    tic=time.perf_counter()
    d=np.load(SRC/'readout.npz',allow_pickle=False)
    phase=np.load(SRC/'phase.npz',allow_pickle=False)
    p=np.load(SRC/'p_last.npy',mmap_mode='r')
    tol=float(json.loads((SRC/'report.json').read_text())['guard'])
    assert np.array_equal(d['ids'],phase['ids'])
    assert not phase['uncertain'].any()
    W,q,b=d['W'],d['q'],d['bias']
    G=W.T[:,None,:]*q[None,:,:]
    h,t,cnt=G.shape
    sel=np.flatnonzero((d['rounded'].argmax(1)==phase['winner'])&phase['adverse'])
    ref=d['rounded']
    assert len(sel)==180 and d['ids'][sel[0]]==5
    full,comparison,witnesses,example=[],[],[],[]
    for n in sel:
        rid=int(d['ids'][n])
        c=int(phase['winner'][n])
        whole,central,order,valid,f=thresholds(p[n].T)
        base=np.diff(whole,axis=1,prepend=0)
        z=np.diff(whole+central,axis=1,prepend=0)
        scores=lambda spikes: np.sum((spikes.T@W.T+b)*q,axis=0)
        assert np.max(abs(scores(z)-ref[n]))<tol
        # Each grouped jump in the count at t adds K_t-K_(t+1).
        K=G[:,:,c,None]-G
        jumps=-np.diff(K,axis=1,append=np.zeros_like(K[:,:1]))
        U=np.cumsum(jumps[np.arange(h)[:,None],order],axis=1)
        U[~valid]=np.inf
        delta=np.concatenate([np.zeros((h,1,cnt)),U],axis=1)
        min_at=delta.argmin(1)
        centered=np.einsum('ht,htc->hc',z-base,K)
        drops=centered-delta.min(1)
        assert drops.min()>-1e-12
        drops=np.maximum(0,drops)
        index=np.argsort(-drops,axis=0,kind='stable')
        prefix=np.vstack([np.zeros(cnt),np.take_along_axis(drops,index,axis=0).cumsum(0)])
        M=ref[n,c]-ref[n]
        retained=M-prefix
        retained[:,c]=np.inf
        # The last row must independently reproduce every D25 pairwise minimum.
        rivals=np.arange(cnt)!=c
        assert np.max(np.abs(retained[-1,rivals]-phase['min_by_rival'][n,rivals]))<tol
        k=int(np.flatnonzero((retained < -tol).any(1))[0])
        assert k>0 and retained[k-1].min()>tol
        j=int(retained[k].argmin())
        chosen=index[:,j]
        # Replay exactly using the selected left endpoints in prefix order.
        best=z.copy()
        for rank,i in enumerate(chosen):
            at=min_at[i,j]
            code=order[i,at-1]+1 if at else 0
            if code:
                res=f[i][code-1]
                assert res>0
                mask=np.array([v>=res for v in f[i]],dtype=int)
                u=(ONE-res)/ONE
                best[i]=np.diff(whole[i]+mask,prepend=0)
            else:
                u=0.
                best[i]=base[i]
            if rank<k:
                assert drops[i,j]>0 and not np.array_equal(z[i],best[i])
                witnesses.append(dict(id=rid,rank=rank+1,neuron=int(i),rival=j,prefix_code=int(code),phase_approx=u,margin_drop=drops[i,j]))
        trace=ref[n]+np.vstack([np.zeros(cnt),np.einsum('ht,htc->hc',best-z,G)[chosen].cumsum(axis=0)])
        dif=trace[:,c]-trace[:,j]
        assert np.max(abs(dif-retained[:,j]))<tol
        subset=z.copy()
        subset[chosen[:k]]=best[chosen[:k]]
        replay=scores(subset)
        assert np.max(abs(replay-trace[k]))<tol
        assert (trace[:k].argmax(1)==c).all() and replay.argmax()!=c
        assert np.count_nonzero((z!=subset).any(1))==k
        rec=dict(id=rid,speaker=int(d['speaker'][n]),label=int(d['labels'][n]),winner=c,rival=j,
                 minimum_counters=k,margin_center=M[j],lower_bound_all_at_k_minus_one=retained[k-1].min(),
                 margin_selected_at_k_minus_one=retained[k-1,j],margin_selected_at_k=retained[k,j],
                 replay_winner=int(replay.argmax()),replay_margin=float(replay[c]-replay[j]),full_minimum=retained[-1].min())
        full.append(rec)
        for rival in np.flatnonzero(rivals):
            possible=np.flatnonzero(retained[:,rival]<-tol)
            comparison.append(dict(id=rid,rival=int(rival),minimum_counters=int(possible[0]) if possible.size else '',
                                   margin_center=M[rival],margin_at_k_minus_one=retained[k-1,rival],
                                   margin_at_k=retained[k,rival],minimum_margin=retained[-1,rival]))
        if rid==5:
            print(rec,flush=True)
            for count in range(h+1):
                example.append(dict(id=rid,n_assigned=count,last_neuron=int(chosen[count-1]) if count else '',
                                    margin_selected=dif[count],minimum_over_rivals=retained[count].min(),
                                    prediction=int(trace[count].argmax())))
    writer('minimum_counters.csv',full)
    writer('minimum_rivals.csv',comparison)
    writer('minimum_witnesses.csv',witnesses)
    writer('minimum_id5.csv',example)
    k=np.array([r['minimum_counters'] for r in full])
    stats={'protocol':'post hoc, conditional on the 180 centre-stable adverse cases',
           'n':len(full),'rival_checks':len(comparison),'guard':tol,'min':int(k.min()),'median':float(np.median(k)),
           'max':int(k.max()),'one':int((k==1).sum()),'one_to_five':int((k<=5).sum()),'at_least_ten':int((k>=10).sum()),
           'at_least_fifty':int((k>=50).sum()),'at_least_hundred':int((k>=100).sum()),
           'guarded_previous_min':min(r['lower_bound_all_at_k_minus_one'] for r in full),
           'guarded_replay_max':max(r['replay_margin'] for r in full),'elapsed_seconds':time.perf_counter()-tic}
    print(stats,flush=True)
    (ROOT/'minimum_stats.json').write_text(json.dumps(stats,indent=2),encoding='utf-8')

if __name__=='__main__':
    evaluate()
