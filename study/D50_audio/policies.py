"""Evaluate fixed masks on the same detected windows in utterance order."""
from trigger import *
from streams import ALIGN
import frozen as m
from segment import align, text

def masks(seed):
    for k,n in [('all',64),('none',0),('first',32),('last',32)]:
        v=np.arange(64)<n
        if k=='last':v=~v
        yield k,0,v
    for r in range(1,5):
        order=np.random.default_rng([5002,seed,r]).permutation(64)
        yield 'random',r,np.isin(np.arange(64),order[:32])
        h=np.r_[order[order<32][:16],order[order>=32][:16]]
        yield 'equal',r,np.isin(np.arange(64),h)

def age_groups(n):
    starts=n.cumsum()-n
    return [starts[n>j]+j for j in range(max(n,default=0))]

def spike(p,g,reset):
    # One initial phase per window. Windows of equal age may run together.
    c=p.cumsum(1)
    u=np.full_like(c[:,0],.5)
    for index in g[1:]:
        u[index]=(u[index-1]+c[index-1,-1])%1.
    u[:,reset]=.5
    c+=u[:,None,:]
    np.floor(c,out=c)
    z=np.diff(c,axis=1,prepend=0.)
    assert z.min()>=0 and z.max()<=1
    return z

def audit(p,z,n,carry):
    # Compute independent counts from a flat sum in each individual recording.
    # All probabilities are nonnegative. Guard the half-integer boundary with
    # a conservative 8*N^2*epsilon bound, and fall back to exact binary ratios.
    a=np.zeros((len(n),32))
    emitted=np.zeros_like(a)
    ix=np.flatnonzero(n)
    start=(n.cumsum()-n)[ix]*16
    a[ix]=np.add.reduceat(p.reshape(-1,32),start,axis=0)
    emitted[ix]=np.add.reduceat(z.reshape(-1,32),start,axis=0)
    if carry:
        intended=np.floor(a+.5)
        gap=np.abs((a-np.floor(a))-.5)
        radius=8*(16*n[:,None]+1)**2*np.finfo(float).eps
        for i,h in np.argwhere(gap<=radius):
            from fractions import Fraction
            b=int(n[:i].sum())
            exact=sum(Fraction(float(v)) for v in p[b:b+n[i],:,h].flat)
            intended[i,h]=(exact+Fraction(1,2))//1
        assert np.array_equal(intended,emitted)
    else:
        assert np.array_equal(np.floor(p.sum(1)+.5),z.sum(1))
    errors=np.abs(a-emitted)
    if carry:assert errors.max()<=.5
    return errors

def sequential(p,z,n,reset):
    # Verify all bits by an independent repeated-subtraction recurrence.
    g=age_groups(n)
    u=np.full((len(n),32),.5)
    for j,index in enumerate(g):
        ids=np.flatnonzero(n>j)
        a=u[ids]
        a[:,reset]=.5
        for t in range(16):
            a+=p[index,t]
            b=a>=1.
            assert np.array_equal(b,z[index,t])
            a-=b
        u[ids]=a

def evaluate(w,x,n,seed):
    cases=list(masks(seed))
    pred=np.empty((len(cases),len(x)),dtype='int16')
    errs=np.empty((2,len(n),32),dtype='float64')
    offsets=np.r_[0,n.cumsum()]
    for j in range(0,len(n),512):
        end=min(len(n),j+512)
        r=slice(j,end)
        f=slice(offsets[j],offsets[end])
        if f.stop==f.start:
            errs[:,r]=0.
            continue
        X=x[f].astype('float64').repeat(2,1)
        g=age_groups(n[r])
        p=m.layer(w,0,X)
        zl=spike(p,g,np.ones(32,bool))
        zc=spike(p,g,np.zeros(32,bool))
        sequential(p,zl,n[r],np.ones(32,bool))
        sequential(p,zc,n[r],np.zeros(32,bool))
        errs[0,r]=audit(p,zl,n[r],False)
        errs[1,r]=audit(p,zc,n[r],True)
        pr=m.layer(w,1,zl)
        pc=m.layer(w,1,zc)
        for k,(key,rep,mask) in enumerate(cases):
            if mask[:32].all():cur=pr
            elif not mask[:32].any():cur=pc
            else:cur=m.layer(w,1,np.where(mask[:32],zl,zc))
            z=spike(cur,g,mask[32:])
            if j==0:sequential(cur,z,n[r],mask[32:])
            else:
                # Verify total emitted counts for each window by an alternative
                # session-wide accumulation and by local rounding on reset units.
                zsum=z.sum(1)
                summed=cur.sum(1)
                fixed=mask[32:]
                assert np.array_equal(zsum[:,fixed],np.floor(summed[:,fixed]+.5))
                rr=np.flatnonzero(n[r])
                first=(n[r].cumsum()-n[r])[rr]
                assert np.array_equal(np.add.reduceat(zsum[:,~fixed],first,axis=0),
                    np.floor(np.add.reduceat(summed[:,~fixed],first,axis=0)+.5))
            logits=m.scores(w,z)
            assert np.isfinite(logits).all()
            pred[k,f]=logits.argmax(1)
    first=offsets[:-1][n>0]
    assert np.all(pred[:,first]==pred[0,first])
    return cases,pred,errs

def aggregate(seed,cases,pred,errs,n,group,ref):
    out=[]
    for ix,(key,rep,mask) in enumerate(cases):
        e=np.where(mask[:32],errs[0],errs[1])
        hyps=np.split(pred[ix],n.cumsum()[:-1])
        al=np.stack([align(a,text(b)) for a,b in zip(ref,hyps,strict=True)])
        delta=pred[ix]!=pred[0]
        changes=np.bincount(np.repeat(np.arange(len(n)),n),weights=delta,minlength=len(n)).astype('int64')
        for g in range(113):
            b=group==g
            row=dict(speaker=g+1,seed=seed,reset=key,replicate=rep,
                changed=int(changes[b].sum()),affected=int((changes[b]>0).sum()),
                abs_error=float(e[b].sum()),above_half=int((e[b]>.5).sum()),maximum=float(e[b].max()))
            for k,val in zip(ALIGN,al[b].sum(0)):row[k]=int(val)
            out.append(row)
    return out

def run():
    check()
    receipt=read(WORK/'stream_check.json')
    assert sha(WORK/'private_inputs.npz')==receipt['inputs']
    assert sha(WORK/'private_reference.npy')==receipt['references']
    with np.load(WORK/'private_inputs.npz',allow_pickle=False) as q:
        x,n,group=q['x'],q['counts'],q['group']
    assert np.all(np.diff(group)>=0) and len(x)==n.sum()
    ref=np.load(WORK/'private_reference.npy',allow_pickle=False)
    records=[]; log=[]; ranks=[]
    started=time.perf_counter()
    for i in range(10):
        seed=129001+i
        w=m.weights(i)
        valid=m.validate(i,w)
        isolated=m.validate(i,w,test=True)
        cases,pred,errs=evaluate(w,x,n,seed)
        rr=aggregate(seed,cases,pred,errs,n,group,ref)
        records.extend(rr)
        np.savez_compressed(WORK/('private_%d.npz'%seed),pred=pred,errs=errs)
        for k,rep,v in cases:
            ranks.append(dict(seed=seed,reset=k,replicate=rep,mask=''.join(str(int(a)) for a in v)))
        log.append(dict(seed=seed,weights_sha256=sha(FROZEN/('crisp_%d.pt'%i)),valid_max_error=valid,
            test_isolated_mismatch=isolated,carry_max_count_error=float(errs[1].max()),
            reset_max_count_error=float(errs[0].max()),checked_windows=int(len(x)),
            first_layer_bits_per_policy=int(len(x)*16*32),last_layer_full_bit_check_windows=int(n[:512].sum())))
        print(seed,'seconds',round(time.perf_counter()-started,2),
            [(k, int((pred[j]!=pred[0]).sum()), sum(r['edits'] for r in rr if r['reset']==k and r['replicate']==rep))
             for j,(k,rep,_) in enumerate(cases[:6])],flush=True)
    table('policy_cells.csv',records)
    table('model_check.csv',log)
    table('masks.csv',ranks)
if __name__=='__main__':
    run()
