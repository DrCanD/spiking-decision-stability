"""Paired implementation benchmark. Both outcomes must be known before stopping."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from analyze import *
def arm(net,x,cache,ref,ids,ab,policy):
    n=len(ids);k=len(cache[-1])
    status=np.zeros((2,n),dtype='B')+1 # 1 positive, 0 unresolved, 2 negative
    y=np.full((2,n,k),-1,dtype='b')
    scores=np.full((n,k,10),np.nan,dtype='f')
    work=[];t0=time.perf_counter()
    for q in range(k):
        active=np.arange(n) if policy=='all' else np.flatnonzero(~(status==2).all(0))
        work.append(len(active))
        for j in range(0,len(active),50):
            ix=active[j:j+50]
            pad=np.pad(ix,(0,50-len(ix)),mode='edge')
            picked=ids[pad]
            states=initial(net,cache,q,50,3)
            s,_,p=net.run(x[picked],states,need_last=True)
            w=torch.from_numpy(ref[picked])
            u=states[-1][:,:,:2,:2].reshape(-1,128)
            vals,_,_,_=ib.bounds(torch.from_numpy(p).reshape(-1,T,H),u,w,ab)
            for pos,field in enumerate(['m','h']):
                label=np.where(vals[field+'l'].numpy()>ib.R,1,np.where(vals[field+'u'].numpy()< -ib.R,2,0))[:len(ix)]
                old=status[pos,ix]
                status[pos,ix]=np.where((label==2)|(old==2),2,np.minimum(label,old))
                y[pos,ix,q]=label
            scores[ix,q]=s[:len(ix)]
    delta=time.perf_counter()-t0
    return dict(method=policy,time_s=delta,processed=sum(work),padded=sum(((u+49)//50)*50 for u in work),
        work=work,matched_negative=int((status[0]==2).sum()),hybrid_negative=int((status[1]==2).sum())),status,y,scores
def go(name):
    out=HERE/'timing'/name
    out.mkdir(exist_ok=False,parents=True)
    x,y,ann,order,prior,targets=start()
    ids=targets[100:300]
    net,ref,_,cache,_=model(name,order,x,y,ann,targets,prior)
    ab=ib.weights(net.fc,net.scale[-1][1])
    _=arm(net,x,[z[:1] for z in cache],ref,ids[:50],ab,'all')
    records=[]
    for call,kind in enumerate(['all','early','early','all']):
        stats,v,pairs,s=arm(net,x,cache,ref,ids,ab,kind)
        stats.update(run=call,start_offset=100,stop_offset=300)
        if call==0:
            original=v.copy();refpair=pairs.copy();baseline=s.copy()
            np.savez(out/'expected.npz',labels=original,pair_status=refpair,scores=baseline,ids=ids,prior=prior)
        else:
            mask=pairs[0]>=0
            assert np.array_equal(mask,pairs[1]>=0)
            assert np.array_equal(original,v) and np.array_equal(pairs[:,mask],refpair[:,mask])
            assert np.array_equal(s[mask].argmax(1),baseline[mask].argmax(1))
            stats['regrouped_max_scorediff']=float(np.max(abs(s[mask]-baseline[mask])))
        print(stamp(),name,stats,flush=True)
        records.append(stats)
    ratios=[records[a]['time_s']/records[b]['time_s'] for a,b in [(0,1),(3,2)]]
    save(out/'result.json',dict(name=name,precommit=digest(HERE/'TIMING_PROTOCOL.md'),code=digest(HERE/'timing_cpu.py'),
          samples=records,ratios=ratios,end=stamp(),mean_ratio=float(np.mean(ratios))))
if __name__=='__main__':
    for name in ['ltb','robust']:go(name)
