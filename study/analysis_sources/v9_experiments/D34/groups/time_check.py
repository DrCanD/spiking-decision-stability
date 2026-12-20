"""Paired post hoc cost measurement. Reuse precisely the frozen, unmodified D33 TF32-PC inputs."""
from run import *
out=here/'timed'
names=['full','one','pca']
budget=60000
def tick():return start('cuda')
def classify(cuts,vectors,A):
    # Input limits give int16 ranks and byte counts 0..4.
    z=(vectors[None]>=cuts[:,0,None,:]).byte()
    for j in [1,2,3]:z.add_(vectors[None]>=cuts[:,j,None,:])
    s=z.view(len(cuts),len(vectors),512,4).sum(3,dtype=torch.int32)
    logits=s.double()@A
    top=logits.topk(2,dim=2)
    return top.indices[:,:,0].byte(),top.values[:,:,0]-top.values[:,:,1]<=B
def solve(name,c,T,A,r):
    ht=c['tree'];gnum=len(ht)-1
    groups_gpu=c['V']
    ta=tick()
    if name!='full':
        margin=score(T,c['box'],c['M'],r,budget)
        safe=margin>B
        tb=tick()
        # A compact work list. The synchronization and transfer of run lengths are charged.
        pairs=(~safe).T.contiguous().nonzero()
        ranks=pairs[:,1].contiguous()
        sizes=torch.sum(~safe,0,dtype=torch.int32).cpu().tolist()
        classes=r[:,None].expand(-1,n).byte().clone()
    else:
        tb=ta;safe=None
        sizes=[len(T)]
        classes=torch.empty((len(T),n),dtype=torch.uint8,device='cuda')
    near=torch.zeros_like(classes,dtype=torch.bool)
    offsets=np.r_[0,np.cumsum(sizes)]
    charged=0
    for j in range(gnum):
        if not sizes[j]:continue
        first,last=int(ht[j]),int(ht[j+1])
        m=last-first
        step=budget//m
        vectors=groups_gpu[first:last]
        for i in range(0,sizes[j],step):
            tail=min(i+step,sizes[j])
            if name=='full':
                ix=slice(i,tail);cuts=T[ix]
            else:
                ix=ranks[offsets[j]+i:offsets[j]+tail];cuts=T.index_select(0,ix)
            choices,unknown=classify(cuts,vectors,A)
            classes[ix,first:last]=choices
            near[ix,first:last]=unknown
            charged+=m*(tail-i)
    if name=='pca':
        classes=classes.index_select(1,c['restore'])
    flags=near.any()
    te=tick()
    assert not flags.item()
    if safe is not None:
        assert np.array_equal(margin.cpu().numpy(),c['saved'][:len(T)])
        assert charged+int(safe.cpu().numpy().sum(0)@np.diff(ht))==len(T)*n
    stats=dict(mode=name,targets=len(T),all_pairs=len(T)*n,box_tests=0 if safe is None else gnum*len(T),
            evaluated=charged,omitted=len(T)*n-charged,screen_s=tb-ta,remainder_s=te-tb,total_s=te-ta,
            compared=int(classes.numel()),near=0)
    return classes,stats
def main():
    t0=time.perf_counter()
    out.mkdir(exist_ok=False)
    torch.set_num_threads(2);torch.set_grad_enabled(False);torch.backends.cuda.matmul.allow_tf32=False
    receipt=json.loads((here/'ranks.json').read_text())
    assert sha(here/'ranks.npz')==receipt['ranks'] and sha(here/'partitions.npz')==receipt['partitions']
    old=src/'grid_pc/tf_raw.npz'
    assert receipt['sources']['grid_pc/tf_raw.npz']==sha(old)
    z=np.load(here/'ranks.npz')
    order=np.load(here/'partitions.npz')['pca']
    t=T=torch.from_numpy(z['T']).cuda()
    V=torch.from_numpy(z['V']).cuda()
    R=z['R']
    A=torch.from_numpy(R.T.copy()).double().cuda()
    ref=torch.from_numpy(z['ref']).cuda()
    expected=torch.from_numpy(np.load(old)['classes']).cuda()
    meta=dict(start=stamp(),device=torch.cuda.get_device_name(),torch=torch.__version__,budget=budget,code=sha(here/'time_check.py'),
              helper=sha(here/'run.py'),timing_plan=sha(here/'TIMING.md'),input_ranks=receipt['ranks'],grid=sha(old),
              pca_s=json.loads((here/'partitions.json').read_text())['pca_seconds'],rank_s=receipt['rank_seconds'])
    cfg={'full':dict(tree=np.array([0,n]),V=V)}
    # One-time setup charged separately. T,V,R and permutation are already available.
    M=weights(R,'cuda')
    all_order=torch.from_numpy(order).cuda()
    split=dict(levels())[8]
    tick()
    for name in ['one','pca']:
        t1=tick()
        a=np.array([0,n]) if name=='one' else split
        opts=dict(tree=a)
        opts['M']=weights(R,'cuda')
        if name=='pca':
            opts['V']=V.index_select(0,all_order);opts['restore']=torch.argsort(all_order)
        else:opts['V']=V
        # All 2048 rank endpoints are calculated once for each group.
        pieces=torch.split(opts['V'],np.diff(a).tolist(),dim=0)
        opts['box']=torch.stack([torch.stack([(f.amin(0) if k==0 else f.amax(0)) for f in pieces]) for k in (0,1)])
        meta[name+'_prepare_s']=tick()-t1
        opts['saved']=np.load(here/'local'/('pca_0.npy' if name=='one' else 'pca_8.npy'))
        cfg[name]=opts
    write(out/'setup.json',meta)
    records=[]
    def measure(method,rep,seq,size):
        z,item=solve(method,cfg[method],T[:size],A,ref[:size])
        assert torch.equal(z,expected[:size])
        item.update(rep=rep,position=seq,table_differences=0,total_with_setup_s=item['total_s']+meta.get(method+'_prepare_s',0.)+(meta['pca_s'] if method=='pca' else 0.))
        records.append(item)
        with (out/'progress.jsonl').open('a') as file:file.write(json.dumps(item)+'\n')
        print(stamp(),method,rep,seq,'s',round(item['total_s'],3),round(item['screen_s'],3),item['omitted'],flush=True)
    for j,method in enumerate(names):measure(method,0,j,200)
    # Conservative warm-up limit. Small batches and fixed launch costs overestimate the work.
    assert sum(r['total_s'] for r in records)*25*3<2300
    for i in range(3):
        for j,method in enumerate(names[i:]+names[:i]):
            measure(method,i+1,j,n)
            assert time.perf_counter()-t0<2300
    put_csv(out/'records.csv',records)
    summary={}
    for key in names:
        L=[r for r in records if r['mode']==key and r['rep']]
        H=[r for r in records if r['mode']=='full' and r['rep']]
        assert [v['rep'] for v in L]==[1,2,3] and len({v['evaluated'] for v in L})==1
        summary[key]=dict(total_s=[v['total_s'] for v in L],
            median_s=float(np.median([v['total_s'] for v in L])),
            median_total_with_setup_s=float(np.median([v['total_with_setup_s'] for v in L])),
            median_screen_s=float(np.median([v['screen_s'] for v in L])),
            median_remainder_s=float(np.median([v['remainder_s'] for v in L])),
            paired_speedup=[a['total_s']/b['total_s'] for a,b in zip(H,L)],
            paired_speedup_with_setup=[a['total_s']/b['total_with_setup_s'] for a,b in zip(H,L)],
            pairs_checked=L[0]['evaluated'],omitted=L[0]['omitted'])
    write(out/'done.json',dict(end=stamp(),seconds=time.perf_counter()-t0,data=summary,main_table_entries=9*n*n,
          table_differences=0,peak_bytes=int(torch.cuda.max_memory_allocated())))
if __name__=='__main__':main()
