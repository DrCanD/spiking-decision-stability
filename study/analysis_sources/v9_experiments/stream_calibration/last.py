"""Final-layer carry and locked the shared code. Runs independently on CPU."""
from pathlib import Path
import tempfile,os,time,sys,json,hashlib,ctypes as ct
for v in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[v]='2'
import numpy as np
H=Path(__file__).resolve().parent
D25=H.parents[1]/'03_Deneyler'/'D25'
dll=ct.CDLL(str(H/'kern.dll'))
dll.events.argtypes=[ct.c_int]*4+[ct.c_void_p]*4
dll.events.restype=ct.c_double

def sha(f):
    with f.open('rb') as src:return hashlib.file_digest(src,'sha256').hexdigest()

def fused(P,u):
    b,t,h=P.shape;m=u.shape[1]
    assert P.dtype==np.float64 and u.dtype==np.float64 and P.flags.c_contiguous and u.flags.c_contiguous
    assert u.shape==(b,m,h) and (u>=0).all() and (u<1).all()
    z=np.empty((b,m,t,h));cnt=np.empty((b,m))
    gap=dll.events(b,m,t,h,*[k.ctypes.data for k in (P,u,z,cnt)])
    assert gap>=0
    return z,cnt,gap

def selftest():
    rng=np.random.default_rng(928)
    for i in range(31):
        x=rng.integers(0,257,size=(i+1,35,16))/256.
        u=rng.integers(0,256,size=(len(x),12,16))/256.
        P=x.cumsum(1)
        z,count,gap=fused(P,u)
        vals=P[:,None]+u[:,:,None]
        alt=np.diff(np.floor(vals),axis=2,prepend=0.)
        assert np.array_equal(z,alt) and np.array_equal(count,alt.sum((2,3)))
        assert gap==np.abs(vals-np.rint(vals)).min()
    print('pass 31 fused-kernel checks',flush=True)

def chunks(n,b):
    for i in range(0,n,b):yield slice(i,min(i+b,n))
def phase(a,ix,r):
    n,h=a.shape;u=np.empty_like(a)
    carry=np.full(h,.5)
    for j,idx in enumerate(ix):
        if r[j]:carry.fill(.5)
        u[idx]=carry
        carry+=a[idx]
        carry-=np.floor(carry)
    return u
def calc(model,tmp):
    start=time.perf_counter()
    root=D25/model
    src=H/('fit_'+model)
    f=json.loads((src/'selection.json').read_text())
    assert f['codes_sha']==sha(src/'codes.npz')
    assert all(sha(H/n)==a for n,a in f['hash'].items())
    c=np.load(src/'codes.npz')
    assert np.array_equal(c[f['selected']],c['selected'])
    meta=json.loads((root/'forward.json').read_text())
    assert f['ck_sha']==meta['ck_sha'] and sha(root/'readout.npz')==meta['readout_sha']
    r=np.load(root/'readout.npz');cert=np.load(root/'phase.npz')
    ids=np.flatnonzero(r['held'])
    assert np.array_equal(ids,r['ids'][ids]) and np.array_equal(ids,cert['ids'][ids])
    sp=r['speaker'][ids];sharp=cert['sharp'][ids];mf=r['mf'][ids].argmax(1)
    assert not cert['uncertain'][ids].any() and np.array_equal(mf,cert['winner'][ids])
    assert np.array_equal(sharp,~cert['adverse'][ids])
    for part in ['fit','tune']:assert len(np.intersect1d(sp,np.load(src/(part+'.npz'))['speaker']))==0
    center=r['rounded'][ids].argmax(1)
    labels=r['labels'][ids]
    q,W,b=r['q'],r['W'],r['bias']
    G=np.ascontiguousarray((q[:,None,:]*W.T[None,:,:]).reshape(-1,len(b)))
    bias=q.sum(0)*b
    p=np.load(root/'p_last.npy',mmap_mode='r')
    n=len(ids);t,h=p.shape[1:]
    assert (t,h)==(100,meta['hidden'])
    print('start',model,n,flush=True)
    d=H/('last_'+model);d.mkdir(exist_ok=False)
    end=np.empty((n,h))
    for s in chunks(n,32):
        a=p[ids[s]]
        end[s]=a.sum(1)
    assert sha(root/'p_last.npy')==meta['p_sha']
    end-=np.floor(end)
    codes=['p128','p0','staggered']
    if f['selected'] not in codes:codes.append(f['selected'])
    shared=np.stack([c[k]/256. for k in codes])
    modes=codes.copy();files={};items={}
    for sid in range(93532,93535):
        perm=np.random.default_rng(sid).permutation(n)
        for res in ['mixed','speaker']:
            ix=perm if res=='mixed' else perm[sp[perm].argsort(kind='stable')]
            fl=np.zeros(n,bool);fl[0]=True
            if res=='speaker':fl[1:]=sp[ix[1:]]!=sp[ix[:-1]]
            name=f'last_{res}_{sid}';modes.append(name)
            u=phase(end,ix,fl)
            assert (u[ix[fl]]==.5).all()
            u.tofile(tmp/name)
            files[name]=(tmp/name).open('rb')
            items[name]=(ix,fl)
            del u
    del end
    out=np.empty((n,len(modes),len(b)));ev=np.empty((n,len(modes)),np.int32)
    g=1.;score_check=0.
    print('offsets prepared',round(time.perf_counter()-start,1),flush=True)
    for s in chunks(n,8):
        m=s.stop-s.start
        u=np.empty((m,len(modes),h))
        u[:,:len(codes)]=shared
        for j,key in enumerate(items,len(codes)):
            u[:,j]=np.fromfile(files[key],dtype='d',count=m*h).reshape(m,h)
        a=p[ids[s]]
        P=a.cumsum(1)
        z,num,gm=fused(P,u)
        g=min(g,gm)
        scores=z.reshape(m*len(modes),-1)@G+bias
        out[s]=scores.reshape(m,len(modes),-1)
        ev[s]=num
        if not s.start%2048:
            diff=np.max(np.abs(((z[0]@W.T+b)*q[None]).sum(1)-out[s][0]))
            score_check=max(score_check,diff)
            print(model,s.start,'secs',round(time.perf_counter()-start,2),'gap',g,flush=True)
        del z,P,a,u
    for x in files.values():x.close()
    pred=out.argmax(2)
    delta=np.max(np.abs(out[:,0]-r['rounded'][ids]))
    assert np.isfinite(out).all() and delta<1e-9 and score_check<1e-9
    assert np.array_equal(pred[:,0],center)
    assert np.all(pred[sharp]==mf[sharp,None])
    stats={}
    for j,key in enumerate(modes):
        pr=pred[:,j]
        if key in items:
            ix,fl=items[key]
            assert np.array_equal(pr[ix[fl]],center[ix[fl]])
            np.savez(d/(key+'.npz'),order=ix,restart=fl,pred=pr,scores=out[:,j],last_events=ev[:,j])
        stats[key]=dict(mismatch=(pr!=mf).sum(),center_flips=(pr!=center).sum(),correct=(pr==labels).sum(),
                        cert_violations=(pr[sharp]!=mf[sharp]).sum(),last_events=ev[:,j].sum())
    np.savez(d/'test.npz',ids=ids,speaker=sp,labels=labels,mf=mf,center=center,sharp=sharp,codes=np.array(codes),
             selected=f['selected'],pred=pred[:,:len(codes)],scores=out[:,:len(codes)],last_events=ev[:,:len(codes)])
    log=dict(model=model,selection=sha(src/'selection.json'),selected=f['selected'],n=n,sharp=sharp.sum(),center_diff=delta,
        independent_diff=score_check,min_gap=g,wall=time.perf_counter()-start,tests=stats,hashes={name:sha(H/name) for name in ['last.py','kern.c','kern.dll']})
    (d/'report.json').write_text(json.dumps(log,indent=2,default=lambda x:x.item()))
    print('DONE',model,round(log['wall'],2),'seconds',f['selected'],stats[f['selected']],stats['p128'],flush=True)
if __name__=='__main__':
    selftest()
    for name in sys.argv[1:]:
        with tempfile.TemporaryDirectory(dir=H) as tmp:
            calc(name,Path(tmp))

