"""FP64 multirecord scan. In each block record r depends only on prior fractional event counts."""
from common import *
import argparse

def phase(prefix,carry,reset):
    # Sum fractional increments only. Each chunk covers at most 32 records.
    totals=prefix[:,-1].frac()
    base=torch.cat([torch.zeros_like(totals[:1]),totals.cumsum(0)])
    idx=np.maximum.accumulate(np.where(reset,np.arange(len(reset)),-1))
    idx=np.concatenate([idx,idx[-1:]])
    j=torch.as_tensor(idx,device=prefix.device)
    init=torch.where((j<0)[:,None],carry[None,:],.5-base[j.clamp_min(0)])
    u=(base+init).remainder(1.)
    return u[:-1,None,:],u[-1,:].clone()

def unit():
    gen=torch.Generator().manual_seed(7825)
    for k in range(21):
        p=torch.randint(0,257,(79,100,8),generator=gen).double()/256
        resets=np.random.default_rng(k).random(len(p))<.15
        carry=torch.rand(8,generator=gen).mul(256).round().double()/256
        slow=carry.clone()
        for s in batch(len(p)):
            u,carry=phase(p[s].cumsum(1),carry,resets[s])
            for a,b,c in zip(p[s],resets[s],u):
                if b:slow.fill_(.5)
                assert torch.equal(c[0],slow)
                slow=(slow+a.sum(0)).frac()
            assert torch.equal(carry,slow)
    print('pass 21 dyadic recurrence tests',flush=True)

def experiment(data,seed,sub,rep):
    tic=time.perf_counter()
    net,meta,root=getnet(data,seed)
    d=H/(('pilot' if sub else 'allcarry')+'_'+root.name)
    d.mkdir(exist_ok=True)
    src=testdata(data,root,sub)
    X=np.load(check(D11/(data.lower()+'100_test.npy')),mmap_mode='r')
    print(root.name,len(src['ids']),'pilot',sub,'running',flush=True)
    n=len(src['ids']);h=meta['hidden'];L=meta['L']
    bad=tensor(0.);gap=tensor(1.);mfgap=tensor(1.)
    center=src['rounded'].argmax(1);mf=src['mf'].argmax(1)
    y=src['labels'];spk=src['speaker'];sharp=src['sharp']
    stats=[]
    def run(ix,reset,mode):
        nonlocal bad,gap
        start=time.perf_counter()
        carry=tensor(np.full((L,h),.5))
        vals=[];events=[]
        for s in batch(n):
            sel=src['ids'][ix[s]]
            a=tensor(X[sel])
            for j,block in enumerate(net.blocks):
                P=op(a,block).cumsum(1)
                if mode=='all' or mode=='last' and j==L-1:
                    u,carry[j]=phase(P,carry[j],reset[s])
                else:u=.5
                a,b,g=spike(P,u)
                bad+=b
                gap=torch.minimum(gap,g)
            vals.append(net.scores(a))
            events.append(a.sum((1,2)))
        order=ix.argsort()
        v=cpu(torch.cat(vals))[order]; e=cpu(torch.cat(events))[order].astype('int32')
        assert np.isfinite(v).all() and not bad.item()
        assert np.max(np.abs(v[ix[reset]]-src['rounded'][ix[reset]]))<1e-9
        return v,e,time.perf_counter()-start
    def metric(mode,sid,res,ix,fl,v,e,ts):
        pred=v.argmax(1)
        assert np.array_equal(pred[ix[fl]],center[ix[fl]])
        if mode!='all': assert np.array_equal(pred[sharp],mf[sharp])
        np.savez(d/f'{mode}_{res}_{sid}.npz',order=ix,restart=fl,pred=pred,scores=v,last_events=e)
        a=dict(mode=mode,seed=sid,order=res,n=n,starts=fl.sum(),elapsed=round(ts,3),
               flips=(pred!=center).sum(),changesMF=(pred!=mf).sum(),correct=(y==pred).sum(),
               broke=((pred!=y)&(y==center)).sum(),fixed=((pred==y)&(y!=center)).sum(),
               changed_on_cert=((pred!=mf)&sharp).sum(),final_events=e.sum())
        stats.append(a);print(json.dumps(a,default=lambda x:x.item()),flush=True)
    v,e,ts=src['rounded'],np.zeros(n,int),0.
    gap0=meta['center_gap']
    assert np.array_equal(v.argmax(1),center)
    # Center baseline is computed once by the separate last-layer evaluation.
    np.savez(d/'source.npz',**src)
    for k in range(rep):
        sid=93532+k
        order=np.random.default_rng(sid).permutation(n)
        for res in ['mixed','speaker']:
            ix=order if res=='mixed' else order[spk[order].argsort(kind='stable')]
            fl=np.zeros(n,bool);fl[0]=True
            if res=='speaker':fl[1:]=spk[ix[1:]]!=spk[ix[:-1]]
            assert fl.sum()==(1 if res=='mixed' else len(np.unique(spk)))
            for mode in ['all']:
                cached=d/f'{mode}_{res}_{sid}.json'
                if cached.exists():
                    chk=json.loads(cached.read_text())
                    assert chk['sha']==digest(H/'stream_all.py') and chk['data']==digest(d/f'{mode}_{res}_{sid}.npz')
                    stats.append(chk['metric']);gap=torch.minimum(gap,tensor(chk['gap']))
                    continue
                v,e,ts=run(ix,fl,mode)
                metric(mode,sid,res,ix,fl,v,e,ts)
                report(dict(sha=digest(H/'stream_all.py'),data=digest(d/f'{mode}_{res}_{sid}.npz'),metric=stats[-1],gap=gap.item()),cached.name,d)
    record=dict(model=root.name,sha=meta['ck_sha'],x_sha=meta['x_sha'],test_n=n,mf_correct=(mf==y).sum(),cert_n=sharp.sum(),
                gap_center=gap0,gap_all=gap.item(),bad=bad.item(),time_all=time.perf_counter()-tic,device=torch.cuda.get_device_name(0),
                results=stats,code={p:digest(H/p) for p in ['common.py','stream_all.py','protocol.md']})
    report(record,'stream.json',d)
    print('DONE',root.name,'seconds',round(time.perf_counter()-tic,2),'gap',gap.item(),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--reps',type=int,default=3)
    p.add_argument('nets',nargs='+')
    a=p.parse_args()
    unit()
    for which in a.nets:
        data,sid=which.split('_')
        experiment(data,int(sid),a.pilot,a.reps)


