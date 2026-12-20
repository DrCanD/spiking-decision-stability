"""Measure complete direct inference, full exact search, and screening with synchronized passage."""
from run import *
def compare():
    B=64
    n=128
    k=4
    pack=dict(np.load(checked(R/'SSC_42.npz')))
    panel=dict(np.load(checked(R/'panel.npz')))
    d=dict(np.load(R/'main/SSC_42/raw.npz'))
    pilot=dict(np.load(R/'pilot/SSC_42/raw.npz'))
    for name in ['direct','path','verdict','witness','minimum','code','integer_replay']:
        assert np.array_equal(d[name][:k+1,:n],pilot[name])
    phases=gpu(np.load(R/'main/SSC_42/starts.npy'))
    net=Model(pack)
    pool=Check(pack,4)
    bound=gpu(pool.variation)
    target=gpu(panel['test'][:n])
    ref=d['center'][:n]
    methods=['direct','screen','exact']
    def once(name,size,contexts):
        torch.cuda.synchronize()
        t=time.perf_counter()
        first=op(target[:size],net.layers[0])
        answer=np.zeros((contexts,size),'i1')
        calls=0
        for i in range(1,contexts+1):
            for sl in chunks(size,B):
                p,logits,_=net.forward(first[sl],phases[i:i+1])
                pred=cpu(logits.argmax(1))
                winners=ref[sl]
                out=np.where(pred==winners,1,-1)
                if name=='screen':
                    mix=net.scores(p)
                    best=torch.as_tensor(winners,device='cuda')
                    low=mix.gather(1,best[:,None])-mix-bound[best]
                    low.scatter_(1,best[:,None],torch.inf)
                    idx=np.flatnonzero((out==1)&(cpu(low.amin(1))<=max(1e-6,pool.guard)))
                if name=='exact':idx=np.arange(len(winners))
                if name!='direct' and len(idx):
                    results=pool.exact(cpu(p[idx]),winners[idx])
                    out[idx]=results['answer']
                    calls+=len(idx)
                answer[i-1,sl]=out
        torch.cuda.synchronize()
        secs=time.perf_counter()-t
        cases=(slice(1,contexts+1),slice(0,size))
        expected=np.where(d['direct'][cases]==ref[:size],1 if name=='direct' else d['verdict'][cases],-1)
        assert np.array_equal(answer,expected)
        return dict(mode=name,seconds=secs,exact_rows=calls)
    for name in methods:once(name,64,1)
    records=[]
    for j in range(3):
        for name in methods[j:]+methods[:j]:
            trial=once(name,n,k)
            records.append(trial)
            print(j,name,trial,flush=True)
    secs={s:float(np.median([r['seconds'] for r in records if r['mode']==s])) for s in methods}
    report=dict(seed=42,n=n,k=k,rows=n*k,threads=4,batch=B,device=torch.cuda.get_device_name(0),
                reference='center',trials=records,median_s=secs,relative_to_exact=secs['exact']/secs['screen'],
                screen_over_matched=secs['screen']/secs['direct'],
                scope='Two warm input batches with a common first-layer probability cache. Median of three synchronized resident repeats after one warm-up per method. Excludes predecessor preparation, file I/O and extra full input witness audit. Includes GPU-CPU output transport. Exact and screened searches include both independent sweeps.')
    save(report,R/'benchmark.json')
    pool.close()
if __name__=='__main__':compare()

