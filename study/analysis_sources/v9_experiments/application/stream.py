"""Frozen CRISP for HAPT in FP64, with comparisons to D08/D10D and a D25 replay."""
import os,sys
sys.dont_write_bytecode=True
for n in ('MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS'):os.environ[n]='1'
from prepare import H,ROOT,sha,dump
import json,time,numpy as np, torch
from scipy import signal,special
from fractions import Fraction as Fr
D=H.parents[1]/'03_Deneyler';sys.path.insert(0,str(D/'D25'))
from phase import solve
from enclose import lib as reverse
SEEDS=[42,123,999,2027,31415,17,73,211,1013,4093]
MODES=['MF','center','first','last','both','previous','periodic4','filters','network']
torch.set_num_threads(1)

def weights(s):
    r=ROOT/'outputs/extension/har'
    path=r/f'crisp_{s}.pt'
    assert sha(path)==json.loads((r/f'pred_crisp_{s}.json').read_text())['weights']
    return {k.removeprefix('net.'):v.numpy().astype('d') for k,v in torch.load(path,weights_only=True,map_location='cpu').items()},sha(path)
def groups(seq):
    p=np.flatnonzero(np.r_[True,seq[1:]!=seq[:-1]])
    assert len(np.unique(seq))==len(p)
    return [slice(i,j) for i,j in zip(p,np.r_[p[1:],len(seq)])]
def poles(w,key,dt):
    d=-np.exp(w[key+'raw_lam'])*dt
    return np.exp(d),np.expm1(d)/d*dt,w[key+'mix']
def kernel(w,key,dt,t):
    a,b,m=poles(w,key,dt)
    return ((b*m)[:,:,None]*np.power(a[:,:,None],np.arange(t))).sum(1)
def filt(x,w,key,dt,ranges=None):
    n,t,h=x.shape
    if ranges is None:
        g=kernel(w,key,dt,t)
        lag=np.arange(t)[:,None]-np.arange(t)
        k=g[:,lag.clip(min=0)]*(lag>=0)
        return np.einsum('htj,njh->nth',k,x)
    a,b,m=poles(w,key,dt)
    out=np.zeros_like(x)
    for seg in ranges:
        seq=x[seg].reshape(-1,h)
        y=out[seg].reshape(-1,h)
        for j in range(h):
            for k in range(m.shape[1]):y[:,j]+=signal.lfilter([b[j,k]*m[j,k]],[1.,-a[j,k]],seq[:,j])
    return out
def layer(w,x,l,dt=.5,ranges=None):
    k='layers.'+str(l)+'.'
    x=x@w[k+'proj.weight'].T+w[k+'proj.bias']
    x=filt(x,w,k+'dend.',dt,ranges)
    x-=w[k+'norm.running_mean']
    x*=w[k+'norm.weight']/np.sqrt(w[k+'norm.running_var']+1e-5)
    x+=w[k+'norm.bias']-w[k+'theta']
    return special.expit(x,out=x)
def read(w,x,dt=.5,ranges=None):
    y=filt(x@w['readout.weight'].T+w['readout.bias'],w,'ro.',dt,ranges)
    return y[:,(1 if dt==.5 else 0)::int(1/dt)].mean(1)
def qcoef(w):
    # z at step t contributes kernel[t'-t] to the output at t' in 1,3,...,15 (zero based).
    g=kernel(w,'ro.',.5,16)
    q=np.array([g[:,(np.arange(1,16,2)-t)[np.arange(1,16,2)>=t]].sum(1)/8 for t in range(16)])
    return q
def bits(p,kind,age,tracker,prev_p=None):
    A=np.cumsum(p,axis=1)
    stop=A[:,-1]
    u=np.empty_like(stop);u.fill(.5)
    if kind in ['carry','periodic']:
        for i in range(1,len(p)):
            if age[i]==0 or (kind=='periodic' and age[i]%4==0):continue
            u[i]=(u[i-1]+stop[i-1])%1.
    elif kind=='previous':
        if prev_p is not None:stop=prev_p.cumsum(1)[:,-1]
        idx=np.flatnonzero(age>0)
        u[idx]=(.5+stop[idx-1])%1.
    else:assert kind=='reset'
    v=A+u[:,None,:];g=np.abs(v-np.rint(v)).min()
    tracker.append(g)
    z=np.diff(np.floor(v),axis=1,prepend=0.)
    assert ((z==0)|(z==1)).all()
    return z
def certify(w,p,center_z,scores,target):
    n,t,h=p.shape;c=6
    q=qcoef(w);W=w['readout.weight'];bias=w['readout.bias']
    G=np.ascontiguousarray(W.T[:,None,:]*q[None])
    assert np.max(np.abs(G))<2.
    coef=np.sum(q,axis=0)*bias
    y=np.ascontiguousarray(target,dtype='i')
    P=np.ascontiguousarray(p.transpose(0,2,1))
    R,j,code,z,center,v,*_=solve(P,G,coef,y,threads=2)
    assert np.array_equal(center,center_z.transpose(0,2,1))
    direct=np.einsum('nht,htc->nc',center,G)+coef
    maxdiff=np.max(np.abs(direct-scores))
    assert maxdiff<1e-10
    Q=2**48
    g=np.rint(G*Q).astype('int64')
    b=np.array([round(Q*Fr(float(bb))*sum(Fr(float(xx)) for xx in qq)) for bb,qq in zip(bias,q.T)],dtype='int64')
    d=-np.diff(g,axis=1,append=np.zeros_like(g[:,:1]))
    masses=[sum(map(int,abs(g[:,:,j]).sum(1)))+abs(int(b[j])) for j in range(c)]
    assert 8*max(masses)<2**63
    vals=np.empty((n,c),'int64'); rep=np.empty_like(vals)
    objs=P,g,d,b,y,vals,code,rep
    assert all(v.flags.c_contiguous for v in objs)
    assert not reverse.reverse(n,h,t,c,*[v.ctypes.data for v in objs],0)
    row=np.arange(n);mask=np.isfinite(R)
    err=np.max(np.abs(R[mask]-vals[mask]/Q))
    vals[row,y]=np.iinfo('int64').max
    lower=vals.min(1); replay=rep[row,y]-rep[row,j];radius=2*(t*h+1)
    sharp=lower>radius;bad=(lower< -radius)&(replay< -radius)
    assert np.all(replay>=lower) and (bad|sharp).all()
    assert np.array_equal(sharp,R.min(1)>0)
    return dict(sharp=sharp,lo=lower,rep=replay,code=code,rival=j,target=y,Q=Q,radius=radius),dict(sharp=sharp.sum(),reversed=bad.sum(),unresolved=(~(bad|sharp)).sum(),max_affine_err=maxdiff,max_margin_err=err)
def run(ds,s,net):
    w,wsha=net;inp=H/(ds+'.npz');data=np.load(inp);tic=time.perf_counter()
    seq=data['session'];ranges=groups(seq);age=np.concatenate([np.arange(g.stop-g.start) for g in ranges])
    x=data['x'].astype('d')
    if ds=='stream':assert np.array_equal(age,data['history'])
    else:assert ds=='reference'
    tracker=[]
    outputs={}
    outputs['MF']=read(w,layer(w,layer(w,x,0,1.),1,1.),1.)
    x=x.repeat(2,axis=1)
    p=layer(w,x,0)
    z=bits(p,'reset',age,tracker)
    p2=layer(w,z,1)
    z2=bits(p2,'reset',age,tracker)
    outputs['center']=read(w,z2)
    outputs['last']=read(w,bits(p2,'carry',age,tracker))
    yy=layer(w,bits(p,'carry',age,tracker),1)
    outputs['first']=read(w,bits(yy,'reset',age,tracker))
    outputs['both']=read(w,bits(yy,'carry',age,tracker))
    yy=layer(w,bits(p,'previous',age,tracker),1)
    outputs['previous']=read(w,bits(yy,'previous',age,tracker,prev_p=p2))
    yy=layer(w,bits(p,'periodic',age,tracker),1)
    outputs['periodic4']=read(w,bits(yy,'periodic',age,tracker))
    del yy,p,z
    filt1=layer(w,x,0,ranges=ranges)
    for name,kind in [('filters','reset'),('network','carry')]:
        filt2=layer(w,bits(filt1,kind,age,tracker),1,ranges=ranges)
        outputs[name]=read(w,bits(filt2,kind,age,tracker),ranges=ranges)
    scores=np.stack([outputs[k] for k in MODES])
    assert np.isfinite(scores).all()
    pred=scores.argmax(2)
    assert np.max(np.abs(scores[1:,age==0]-outputs['center'][age==0]))<1e-10
    assert (pred[1:,age==0]==pred[1,age==0]).all()
    assert np.array_equal(pred[4,age<=1],pred[5,age<=1])
    assert np.array_equal(pred[4,age<=3],pred[6,age<=3])
    extra={};aux={};y=data['label']
    if ds=='reference':
        orig=np.load(D/'D10D_Ince_Hareket/test'/f'har_{s}.npz')
        ids=data['ids']
        assert np.array_equal(y,orig['y'][ids]) and np.array_equal(data['user'],orig['subjects'][ids])
        extra.update(archive_MF_mismatch=(orig['mf'][ids]!=pred[0]).sum(),archive_center_mismatch=(orig['D2'][0,ids]!=pred[1]).sum())
    for i in range(2):
        target=MODES[i]
        out,summ=certify(w,p2,z2,outputs['center'],pred[i])
        aux.update({target+'_'+k:v for k,v in out.items()})
        extra[target]=summ
        assert (pred[3,out['sharp']]==pred[i,out['sharp']]).all()
    base=H/'runs'/f'{ds}_{s}'
    np.savez_compressed(base.with_suffix('.npz'),names=MODES,scores=scores,pred=pred,age=age,**aux)
    meta=dict(dataset=ds,seed=s,n=len(seq),min_gap=min(tracker),final_classes=pred.shape,seconds=time.perf_counter()-tic,
              weights=wsha,source=sha(inp),protocol=sha(H/'protocol.md'),code=sha(H/'stream.py'),result=sha(base.with_suffix('.npz')),
              phase_hash=sha(D/'D25/phase.dll'),reverse_hash=sha(D/'D25/reverse.dll'),extra=extra)
    dump(meta,base.with_suffix('.json'))
    use=(data['lane']==0)&(y>=0) if ds=='stream' else (y>=0)
    print(ds,s,'n',use.sum(),'accuracy',np.round(100*(pred[:,use]==y[use]).mean(1),2),'changes',np.sum(pred[:,use]!=pred[1,use],1),'secs',round(meta['seconds'],2),'gap',meta['min_gap'],'extras',json.dumps(extra,default=lambda x:x.item()),flush=True)
if __name__=='__main__':
    (H/'runs').mkdir(exist_ok=True)
    info=json.loads((H/'inputs.json').read_text())
    assert sha(H/'reference.npz')==info['ref_inputs'] and sha(H/'stream.npz')==info['inputs']
    assert all(sha(H/k)==a for k,a in info['proc'].items())
    for seed in [int(v) for v in sys.argv[1:]] or SEEDS:
        net=weights(seed)
        for source in ['reference','stream']:
            done=H/'runs'/f'{source}_{seed}.json'
            if done.exists():
                rec=json.loads(done.read_text())
                assert rec['code']==sha(H/'stream.py') and rec['result']==sha(done.with_suffix('.npz'))
                continue
            run(source,seed,net)

