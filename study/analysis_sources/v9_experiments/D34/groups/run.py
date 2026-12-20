"""Enumerate raw LIF predecessor boxes by depth with fixed-point D33 class-gap guard."""
from compress import *
import torch,csv,sys
def put_csv(p,rows):
    with p.open('x',newline='') as f:
        t=csv.DictWriter(f,fieldnames=list(rows[0]));t.writeheader();t.writerows(rows)
def start(dev):
    if dev=='cuda':torch.cuda.synchronize()
    return time.perf_counter()
def groups(v,a):
    lo=np.minimum.reduceat(v,a[:-1],axis=0)
    hi=np.maximum.reduceat(v,a[:-1],axis=0)
    return np.stack((lo,hi))
def score(T,V,M,ref,budget):
    # V has shape [2,g,2048]. Positive and negative parts of each class
    # difference select the low and high endpoint, respectively.
    dev=T.device
    g=V.shape[1]
    out=torch.empty(len(T),g,dtype=torch.float64,device=dev)
    block=max(2,min(budget//g,256))
    for k in range(10):
        who=torch.where(ref==k)[0]
        if len(who)==0:continue
        matrix=M[k]
        for ix in who.split(block):
            z=T[ix]
            c=(V[None]>=z[:,0,None,None,:]).byte()
            for j in (1,2,3):c.add_(V[None]>=z[:,j,None,None,:])
            cnt=c.view(len(ix),2,g,512,4).sum(4,dtype=torch.int32)
            a=cnt.transpose(1,2).reshape(-1,1024).double()
            out[ix]=(a@matrix).amin(1).view(len(ix),g)
    return out.long()
def weights(R,device):
    d=R[:,None,:]-R[None,:,:]
    P=np.concatenate([np.maximum(d,0),np.minimum(d,0)],axis=2)
    m=P[~np.eye(10,dtype=bool)].reshape(10,9,1024).transpose(0,2,1).copy()
    assert 16*np.abs(m).sum(1).max()<2**52
    return torch.from_numpy(m).double().to(device)
def count(scheme,h,a,margin,hits,correct,elapsed,build,sorttime):
    safe=margin>B;negative=margin< -B;uncertain=~(safe|negative)
    width=np.diff(a);g=len(width);pairs=len(margin)*n
    known=np.add.reduceat(hits,a[:-1],axis=1,dtype=np.int32)
    assert (known>=0).all() and (known<=width[None,:]).all()
    assert not np.any(safe&(known>0))
    assert not np.any((known>0)&~negative)
    certified=safe.all(1);vulnerable=negative.any(1);ambiguous=~(certified|vulnerable)
    unchanged=~hits.any(1)
    assert not (certified&~unchanged).any()
    saved=int(safe.sum(0)@width);eligible=int((known==0).sum(0)@width)
    unchanged_pairs=pairs-int(hits.sum())
    return dict(tree=scheme,depth=h,groups=g,min_size=int(width.min()),max_size=int(width.max()),
        n=len(margin),pairs=pairs,tests=int(margin.size),tests_pct=100*g/n,certified=int(certified.sum()),
        certified_pct=float(certified.mean()*100),certified_correct=int((certified&correct).sum()),certified_wrong=int((certified&~correct).sum()),
        synthetic_possible=int(vulnerable.sum()),unknown=int(ambiguous.sum()),
        finite_constant=int(unchanged.sum()),finite_affected=int((~unchanged).sum()),finite_constant_but_box_changes=int((unchanged&vulnerable).sum()),
        safe_blocks=int(safe.sum()),strictly_negative_blocks=int(negative.sum()),uncertain_blocks=int(uncertain.sum()),
        finite_constant_blocks=int((known==0).sum()),finite_affected_blocks=int((known>0).sum()),
        false_safe_pairs=int(known[safe].sum()),certified_pairs=saved,certified_pairs_pct=100*saved/pairs,
        finite_unchanged_pairs=unchanged_pairs,captured_of_unchanged_pct=100*saved/unchanged_pairs,
        unchanged_uniform_block_pairs=eligible,uniform_loss_pairs=eligible-saved,mixed_loss_pairs=unchanged_pairs-eligible,
        effective_work_units=margin.size+pairs-saved,work_units_vs_direct_pct=100*(margin.size+pairs-saved)/pairs,
        tree_seconds=sorttime,box_setup_s=build,margin_s=elapsed)
def run(phase):
    assert phase in ('pilot','local','smoke')
    dev='cpu' if phase=='pilot' else 'cuda'
    limit=100 if phase=='pilot' else (100 if phase=='smoke' else n)
    maxh=5 if phase=='pilot' else 11
    t0=time.perf_counter()
    out=here/phase;out.mkdir(exist_ok=False)
    torch.set_grad_enabled(False);torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    prep=json.loads((here/'ranks.json').read_text())
    part=json.loads((here/'partitions.json').read_text())
    assert prep['protocol']==part['protocol']==sha(here/'PROTOCOL.md')
    assert prep['ranks']==sha(here/'ranks.npz') and prep['partitions']==sha(here/'partitions.npz')
    raw=src/'grid_pc/tf_raw.npz'
    assert sha(raw)==prep['sources']['grid_pc/tf_raw.npz']
    info=dict(start=stamp(),protocol=prep['protocol'],code=sha(here/'run.py'),prepared=sha(here/'ranks.json'),torch=torch.__version__,numpy=np.__version__,
            device=dev,hardware=torch.cuda.get_device_name() if dev=='cuda' else 'CPU',limit=limit,depth=maxh)
    write(out/'start.json',info)
    z=np.load(here/'ranks.npz')
    g=np.load(raw)
    ref=z['ref'][:limit];correct=g['labels'][:limit]==ref
    hits=g['classes'][:limit]!=ref[:,None]
    assert np.array_equal(z['ref'],g['ref'])
    T=torch.from_numpy(z['T'][:limit]).to(dev)
    r=torch.from_numpy(ref).to(dev)
    M=weights(z['R'],dev)
    U=z['V'];partitions=np.load(here/'partitions.npz')
    rows=[];signals={}
    budget=65536 if dev=='cuda' else 1024
    score(T[:20],torch.from_numpy(np.stack([U[:8],U[:8]])).to(dev),M,r[:20],budget)
    for scheme in ('pca','random'):
        order=partitions[scheme]
        u=U[order];chg=hits[:,order]
        for h,a in levels():
            if h>maxh:break
            k=2**h
            ts=start(dev)
            V=torch.from_numpy(groups(u,a)).to(dev)
            tb=start(dev)
            result=score(T,V,M,r,budget)
            te=start(dev)
            margin=result.cpu().numpy()
            assert margin.shape==(limit,k)
            if h:
                assert (margin.reshape(len(margin),-1,2).min(2)>=previous).all()
            elif scheme=='random':assert np.array_equal(margin,global_bound)
            else:global_bound=margin.copy()
            previous=margin
            row=count(scheme,h,a,margin,chg,correct,te-tb,tb-ts,part[scheme+'_seconds'])
            signals[f'{scheme}_{h}_safe_pairs']=(margin>B).astype('int32')@np.diff(a)
            signals[f'{scheme}_{h}_worst']=margin.min(1)
            signals[f'{scheme}_{h}_worst_group']=margin.argmin(1)
            with (out/f'{scheme}_{h}.npy').open('xb') as f:np.save(f,margin)
            rows.append(row)
            with (out/'progress.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
            print(stamp(),scheme,k,row['certified'],row['certified_pairs'],row['uncertain_blocks'],round(row['margin_s'],3),flush=True)
            if dev=='cuda' and h==8 and limit==5000:assert (te-tb)*32<1800
    signals.update(targets=z['y'][:limit],correct=correct,ref=ref,finite_changes=hits.sum(1))
    with (out/'targets.npz').open('xb') as f:np.savez_compressed(f,**signals)
    put_csv(out/'summary.csv',rows)
    write(out/'done.json',dict(end=stamp(),seconds=time.perf_counter()-t0,margin_s=sum(r['margin_s'] for r in rows),
             tested=sum(r['tests'] for r in rows),allocated=int(torch.cuda.max_memory_allocated()) if dev=='cuda' else None))
if __name__=='__main__':run(sys.argv[1])
