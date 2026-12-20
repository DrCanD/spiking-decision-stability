"""Audit fixed finite predecessor families and held-early-state continuous output families."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from forward import *
import ifbounds as ib
import csv
def zload(p):return dict(np.load(p,allow_pickle=False))
def writecsv(path,rows):
    with path.open('x',newline='',encoding='utf8') as f:
        table=csv.DictWriter(f,fieldnames=list(rows[0]));table.writeheader();table.writerows(rows)
def classes(m,k,f):
    lo=m[f+'l'][:,:k];hi=m[f+'u'][:,:k]
    assert np.all(lo<=hi)
    return np.where((lo>ib.R).all(1),1,np.where((hi < -ib.R).any(1),-1,0))
def signs(values):
    return dict(positive=int(np.sum(values==1)),negative=int(np.sum(values==-1)),unknown=int(np.sum(values==0)))
def score_modes(net,obs,d,mode,stored):
    ids=obs['ids'];prior=obs['prior'];n=len(ids);k=len(prior)
    ab=ib.weights(net.fc,net.scale[2][1])
    assert all(np.array_equal(a.numpy(),b) for a,b in zip(ab,sf.scale(net)))
    p=np.load(d/('p%d.npy'%mode),mmap_mode='r') if mode!=1 else None
    records={}
    t={q:0. for q in ['fetch','integer','hybrid_fp32','matched_fp32']}
    err=dict(offgrid_current=0,offgrid_raw=0,matched_different_decisions=0,matched_max_abs=0.,mincurrent=0.,maxcurrent=0.)
    t0=time.perf_counter()
    for first in range(0,n,50):
        s0=time.perf_counter();sl=slice(first,first+50)
        b=len(ids[sl])
        w=np.repeat(obs['reference'][sl],k)
        u=torch.from_numpy(np.tile(obs['previous_u'],(b,1)))
        p0=np.repeat(stored[ids[sl]].reshape(b,T,H),k,axis=0) if p is None else np.array(p[sl],copy=True).reshape(-1,T,H)
        P=torch.from_numpy(p0)
        err['mincurrent']=min(err['mincurrent'],float(p0.min()));err['maxcurrent']=max(err['maxcurrent'],float(p0.max()))
        t['fetch']+=time.perf_counter()-s0
        s0=time.perf_counter()
        v,upper,bad,offbad=ib.bounds(P,u,torch.from_numpy(w),ab,True)
        err['offgrid_current']+=bad;err['offgrid_raw']+=offbad
        t['integer']+=time.perf_counter()-s0
        s0=time.perf_counter()
        v['hybrid']=ib.replay_tail(P,ib.representable(upper),net.scale[2][1],net.fc)
        t['hybrid_fp32']+=time.perf_counter()-s0
        s0=time.perf_counter()
        observed=obs['scores'][mode-1,sl].reshape(-1,10)
        tail=ib.replay_tail(P,u,net.scale[2][1],net.fc).numpy()
        err['matched_max_abs']=max(err['matched_max_abs'],float(np.max(abs(tail-observed))))
        err['matched_different_decisions']+=int(np.sum(tail.argmax(1)!=observed.argmax(1)))
        t['matched_fp32']+=time.perf_counter()-s0
        for key,tensor in v.items():records.setdefault(key,[]).append(tensor.numpy())
    vals={q:np.concatenate(r).reshape(n,k,*r[0].shape[1:]) for q,r in records.items()}
    vals['scores']=obs['scores'][mode-1]
    vals.update({q:obs[q] for q in ['ids','prior','reference','label']})
    assert np.all(vals['ml']<=vals['mu']) and np.all(vals['hl']<=vals['hu'])
    if mode==1:
        # No early context changes in the independent last-only family.
        assert np.array_equal(vals['hl'],np.repeat(vals['hl'][:,0:1],k,1))
        expected=zload(EXT/net.model/'cert_reset.npz')
        assert np.array_equal(vals['hl'][:,0],expected['lower'][ids])
        priorall=zload(EXT/net.model/'all_pairs.npz')
        assert np.array_equal(priorall['ids'][:n],ids)
        assert np.all(vals['ml'].min(1)>=priorall['lower'][:n])
    return vals,dict(err,timing=t,seconds=time.perf_counter()-t0)
def replay_selected(net,x,d,mode,states,obs,v,f,stored):
    # Recompute the previous images using the original network and initialise the next
    # recording from their fresh states. No cross-image, cross-layer state mixing.
    ids=obs['ids'];prior=obs['prior'];ref=obs['reference']
    k=len(prior);n=len(ids);thr=v[f+'u']
    minima=thr.min(1);worst=thr.argmin(1)
    chosen=np.flatnonzero(minima< -ib.R)
    a,_=sf.scale(net)
    z=np.zeros((n,10),dtype=np.float32)
    checked=np.zeros(n,bool)
    idx=np.arange(n)
    at=v[f+'r'][idx,worst]
    upper=a[ref]<a[at]
    scores=v['scores' if f=='m' else 'hybrid'][idx,worst]
    if mode!=1:cache=np.load(d/f'p{mode}.npy',mmap_mode='r')
    maxerr=0.;indicators=0
    t0=time.perf_counter()
    for first in range(0,len(chosen),50):
        ix=chosen[first:first+50]
        pad=np.pad(ix,(0,50-len(ix)),mode='edge')
        j=worst[pad]
        init=[v0[j] if layer>=3-mode else net.u for layer,v0 in enumerate(states)]
        if f=='h':
            init[2]=torch.full_like(init[2],net.u)
            init[2][:,:,:2,:2]=ib.representable(torch.from_numpy(upper[pad])).reshape(-1,32,2,2)
        q,_,p=net.run(x[ids[pad]],init,need_last=True)
        ppm=cache[pad,j] if mode!=1 else stored[ids[pad]]
        assert np.array_equal(p.reshape(-1,T,H),ppm.reshape(-1,T,H))
        maxerr=max(maxerr,float(abs(q-scores[pad]).max()))
        indicators+=int(np.sum(q[:len(ix)].argmax(1)!=scores[ix].argmax(1)))
        z[ix]=q[:len(ix)]
        checked[ix]=z[ix].argmax(1)!=ref[ix]
    elapsed=time.perf_counter()-t0
    result=dict(selected=len(chosen),fp32_verified=int(checked.sum()),scores_max_abs=maxerr,
                paired_fp32_decision_discrepancy=indicators,replay_seconds=elapsed)
    return dict(selected=chosen,predecessor=prior[worst],worst=worst,upper=upper,actual=z,verified=checked,rival=at,margin=minima),result
def classify(name,mode,v,selected):
    rows=[]
    ref=v['reference'];label=v['label'];n=len(ref)
    for k in (1,2,4,8,16):
        if k>len(v['prior']):continue
        for fam,field in [('m','scores'),('h','hybrid')]:
            status=classes(v,k,fam)
            scores=v[field][:,:k];ys=scores.argmax(2)
            neg=v[fam+'u'][:,:k]<-ib.R
            cert=v[fam+'l'][:,:k]>ib.R
            change=ys!=ref[:,None]
            ok=change&neg
            ties=(scores==scores.max(2,keepdims=True)).sum(2)>1
            r=np.arange(n);u=v[fam+'u'][:,:k].argmin(1)
            lost=change&(ref[:,None]==label[:,None])
            gain=change&(ys==label[:,None])
            rows.append(dict(name=name,mode=mode,family=fam,k=k,n=n,pairs=n*k,
                **signs(status),positive_pct=float(100*(status==1).mean()),negative_pct=float(100*(status==-1).mean()),
                positive_pairs=int(cert.sum()),negative_pairs=int(neg.sum()),unknown_pairs=int((~(cert|neg)).sum()),
                fp32_pair_changes=int(change.sum()),fp32_changed_targets=int(change.any(1).sum()),fp32_pairs_pct=float(100*change.mean()),
                fp32_pair_negative_verified=int(ok.sum()),fp32_target_negative_verified=int(ok.any(1).sum()),
                fp32_strongest_verified=int(ok[r,u].sum()),fp32_nonnegative_changes=int((change&~neg).sum()),
                fp32_negative_no_change=int((neg&~change).sum()),fp32_lost=int(lost.sum()),fp32_fixed=int(gain.sum()),
                fp32_other=int(change.sum()-lost.sum()-gain.sum()),fp32_correct=int((ys==label[:,None]).sum()),
                fp32_ties=int(ties.sum()),guaranteed_wrong=int(((status==1)&(ref!=label)).sum()),
                fp32_targets_lost=int(lost.any(1).sum()),fp32_targets_fixed=int(gain.any(1).sum()),
                max_error_status=int(np.sum(status<0)-np.sum(ok.any(1)))))
    return rows
def overlap(modes,ids):
    result=[]
    for f0,k0,f1,k1 in [('m',1,'m',2),('m',1,'m',3),('m',2,'m',3),('h',1,'h',2),('h',2,'h',3),
                         ('m',1,'h',1),('m',2,'h',2),('m',3,'h',3)]:
        x=modes[k0,f0];y=modes[k1,f1]
        for j in [1,2,4,8,16]:
            if x.shape[1]<j:break
            a=x[:,:j].any(1);b=y[:,:j].any(1)
            result.append(dict(n=len(ids),k=j,source=f0+str(k0),dest=f1+str(k1),source_neg=int(a.sum()),dest_neg=int(b.sum()),
                    both=int((a&b).sum()),only_source=int((a&~b).sum()),only_dest=int((b&~a).sum()),neither=int((~a&~b).sum())))
    return result
def proof(name,label):
    tstart=time.perf_counter()
    d=HERE/label/name;out=d/'analysis'
    if not (d/'forward.json').exists():raise ValueError('no complete data')
    receipt=read(d/'forward.json')
    assert receipt['observed']==digest(d/'observed.npz')
    assert read(d/'frozen.json')['protocol']==digest(HERE/'PROTOCOL.md')
    assert read(d/'frozen.json')['forward']==digest(HERE/'forward.py')
    obs=zload(d/'observed.npz')
    x,y,ann,order,priors,targets=start()
    ids=obs['ids'];prior=obs['prior']
    assert np.array_equal(ids,targets[:len(ids)]) and np.array_equal(prior,priors[:len(prior)])
    net,ref,old,cache,stored=model(name,order,x,y,ann,ids,prior)
    assert np.array_equal(ref[ids],obs['reference'])
    assert np.array_equal(obs['previous_u'],cache[-1][:,:,:2,:2].reshape(-1,H))
    assert np.array_equal(obs['label'],y[ids])
    _,v0,_=net.run(x[np.resize(prior,50)])
    states=[t[:len(prior)] for t in v0]
    assert all(np.array_equal(a.numpy(),b) for a,b in zip(states,cache))
    out.mkdir(exist_ok=False)
    rows=[];negatives={};correspondence=[]
    for i in [1,2,3]:
        v,meta=score_modes(net,obs,d,i,stored)
        save(out/('time%d.json'%i),meta)
        np.savez(out/f'mode{i}.npz',**v)
        selected={}
        print(stamp(),name,i,meta,flush=True)
        for f in ['m','h']:
            chosen,stats=replay_selected(net,x,d,i,states,obs,v,f,stored)
            selected[f]=chosen
            np.savez(out/f'witness_{f}{i}.npz',**chosen)
            negatives[i,f]=v[f+'u']<-ib.R
            row=dict(mode=i,family=f,**stats)
            correspondence.append(row)
            print(stamp(),name,row,flush=True)
        rows+=classify(name,i,v,selected)
    writecsv(out/'summary.csv',rows)
    writecsv(out/'overlap.csv',overlap(negatives,ids))
    writecsv(out/'replay.csv',correspondence)
    summary=dict(name=name,n=len(ids),k=len(prior),reset_correct=int(np.sum(ref[ids]==y[ids])),
            reset_decisions=int(np.sum(ref[ids]!=ann[ids])),elapsed=time.perf_counter()-tstart,
            analyses=digest(HERE/'analyze.py'),formula=digest(HERE/'ifbounds.py'),end=stamp())
    save(out/'analysis.json',summary)
    print(stamp(),summary,flush=True)
if __name__=='__main__':proof(sys.argv[1],sys.argv[2])
