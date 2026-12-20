"""Locked D27 CPU forward pass. Unmodified frozen model, no external writes."""
import sys,os,datetime,time,json,hashlib
from pathlib import Path
HERE=Path(__file__).resolve().parent
EXT=HERE.parents[1]/'external'
os.environ.update(OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',KMP_BLOCKTIME='1')
sys.dont_write_bytecode=True
sys.path.insert(0,str(EXT))
import signed as sf
import cnn
from cnn import Net,sources,torch,F,np
T=32;H=128
def stamp():return datetime.datetime.now().astimezone().isoformat()
def save(p,x):
    with p.open('x',encoding='utf8') as f:json.dump(x,f,indent=2)
def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def start():
    x,y,ann,order=sources()
    prior=np.random.default_rng(320032).permutation(order[:5000])[:16]
    ids=order[5000:]
    assert len(np.unique(prior))==16 and not np.intersect1d(ids,prior).size
    return x,y,ann,order,prior,ids
def model(name,order,x,y,ann,ids,prior):
    net=Net(name)
    d=EXT/name
    base=np.load(d/'base.npz')
    assert np.array_equal(base['order'],order) and np.array_equal(base['label'],y)
    assert digest(net.path)==read(d/'base.json')['weights']
    assert digest(EXT/'cnn.py')==read(d/'base.json')['code']
    assert np.array_equal(base['ann'],ann)
    ref=base['reset'].argmax(1)
    prev=np.load(d/'carry.npz')
    assert np.array_equal(prev['ids'],order[5000:]) and np.array_equal(prev['reset'],ref[order[5000:]])
    assert np.array_equal(base['reset'],np.load(cnn.D27/'results'/(name+'_scores.npy'))[:,-1])
    states=[np.load(d/f'state{i}.npy',mmap_mode='r') for i in range(3)]
    stored=np.load(d/'signed.npy',mmap_mode='r')
    check=np.resize(prior,50)
    pscore,v,_=net.run(x[check])
    assert all(np.array_equal(v[i].numpy(),states[i][check]) for i in range(3))
    assert np.array_equal(pscore.argmax(1),ref[check])
    cache=[np.array(a[prior],copy=True) for a in states]
    return net,ref,base['reset'],cache,stored
def prepare_early(net,x):
    p=F.conv2d(x,*net.layers[0])*net.scale[0][0]
    v=net.u
    h=[]
    for _ in range(T):
        v=v+p
        z=(v>=1).float()
        v=v-z
        z=F.avg_pool2d(z*net.scale[0][1],2)
        h.append(F.conv2d(z,*net.layers[1])*net.scale[1][0])
    return h
def two(net,h,state):
    # Same CPU batch layout as cnn.Net.run, with the first layer and input to the second reused.
    hist=[];out=None
    v1,v2=state[1:]
    for t,p1 in enumerate(h):
        v1=v1+p1
        z=(v1>=1).float()
        v1=v1-z
        z=F.avg_pool2d(z*net.scale[1][1],2)
        p=F.conv2d(z,*net.layers[2])*net.scale[2][0]
        v2=v2+p
        z=(v2>=1).float()
        v2=v2-z
        hist.append(p[:,:,:2,:2])
        z=F.avg_pool2d(z*net.scale[2][1],2)
        score=F.linear(z.flatten(1),*net.fc)
        out=score if t==0 else out+score
    return out.numpy(),torch.stack(hist,1).numpy()
def initial(net,cache,k,b,mode):
    return [torch.from_numpy(np.repeat(arr[k:k+1],b,axis=0)) if j>=3-mode else net.u for j,arr in enumerate(cache)]
def go(name,label):
    torch.set_num_threads(2)
    trial=label=='pilot'
    t0=time.perf_counter()
    x,y,ann,order,priors,targets=start()
    n,k=(100,4) if trial else (5000,16)
    prior=priors[:k];ids=targets[:n]
    net,ref,base,cache,signed=model(name,order,x,y,ann,ids,prior)
    folder=HERE/label/name
    folder.mkdir(parents=True,exist_ok=False)
    random=np.random.default_rng(320032)
    save(folder/'frozen.json',dict(name=name,n=n,k=k,previous=prior.tolist(),start=stamp(),protocol=digest(HERE/'PROTOCOL.md'),
         forward=digest(HERE/'forward.py'),cnn=digest(EXT/'cnn.py'),signed=digest(EXT/'signed.py'),torch=torch.__version__,numpy=np.__version__,
         hash_model=digest(net.path),threads=torch.get_num_threads()))
    shape=(n,k,T,H)
    outputs={j:np.lib.format.open_memmap(folder/('p%d.npy'%j),mode='w+',shape=shape,dtype='f') for j in [2,3]}
    sc=np.empty((3,n,k,10),np.float32)
    t={key:0. for key in ['last','first_layers_cache','two','three','control','current_write']}
    control_maxerr=np.zeros(3)
    t1=time.perf_counter()
    for pos in range(0,n,50):
        sl=slice(pos,pos+50);ii=ids[sl];xx=x[ii];b=len(ii)
        a=time.perf_counter()
        h=prepare_early(net,xx)
        t['first_layers_cache']+=time.perf_counter()-a
        p0=np.array(signed[ii],copy=True)
        if trial or pos%500==0:
            a=time.perf_counter()
            s,_,p=net.run(xx,need_last=True)
            assert np.array_equal(p,p0) and np.array_equal(s.argmax(1),ref[ii])
            control_maxerr[0]=max(control_maxerr[0],float(abs(s-base[ii]).max()))
            t['control']+=time.perf_counter()-a
        for r in range(k):
            orig=initial(net,cache,r,b,3)
            a=time.perf_counter()
            s1=sf.scores(net,p0,orig[2].numpy()[:,:,:2,:2])
            t['last']+=time.perf_counter()-a
            a=time.perf_counter()
            s2,p2=two(net,h,orig)
            t['two']+=time.perf_counter()-a
            a=time.perf_counter()
            s3,_,p3=net.run(xx,orig,need_last=True)
            t['three']+=time.perf_counter()-a
            a=time.perf_counter()
            sc[:,sl,r]=np.stack((s1,s2,s3))
            for layer,p in ((2,p2),(3,p3)):outputs[layer][sl,r]=p.reshape(-1,T,H)
            t['current_write']+=time.perf_counter()-a
            if trial or (pos%500==0 and r==pos//500):
                a=time.perf_counter()
                for mode,expected,trialp in [(1,s1,p0),(2,s2,p2)]:
                    ytest,_,ztest=net.run(xx,initial(net,cache,r,b,mode),need_last=True)
                    assert np.array_equal(ytest.argmax(1),expected.argmax(1)) and np.array_equal(ztest,trialp)
                    control_maxerr[mode]=max(control_maxerr[mode],float(abs(ytest-expected).max()))
                t['control']+=time.perf_counter()-a
        elapsed=time.perf_counter()-t1
        if trial or pos%250==0 or pos+50==n:
            print(stamp(),name,pos+50,n,'pair_per_mode',k*(pos+50),'elapsed',round(elapsed,3),'est_sec_total',round(elapsed*n/(pos+50),2),flush=True)
        if pos==200 and not trial and elapsed*n/(pos+50)>2400:raise RuntimeError('projected > 40 minutes')
    for f in outputs.values():f.flush()
    assert np.isfinite(sc).all()
    np.savez(folder/'observed.npz',ids=ids,prior=prior,reference=ref[ids],label=y[ids],ann=ann[ids],
             previous_u=cache[2][:,:,:2,:2].reshape(k,H),scores=sc)
    stats=dict(name=name,end=stamp(),n=n,k=k,seconds=time.perf_counter()-t0,components_s=t,reset_last_two_control_max_errors=control_maxerr.tolist(),
                    observed=digest(folder/'observed.npz'),nbytes=int(sum(f.nbytes for f in outputs.values())))
    save(folder/'forward.json',stats)
    print(stamp(),stats,flush=True)
if __name__=='__main__':
    assert sys.argv[1] in ['ltb','robust'] and sys.argv[2] in ['pilot','main']
    go(*sys.argv[1:])
