"""Post-outcome certificate for D49. D40 enumeration with fixed final columns."""
from design import HERE, SEEDS, Path, np, masks, load, save
from calibrate import split
from replay import stream,calibration
from fractions import Fraction as Fr
import argparse
import frozen as m

def qcoef(w):
    g=m.kernel(w,'ro.',.5,16)
    return np.array([g[:,(np.arange(1,16,2)-t)[np.arange(1,16,2)>=t]].sum(1)/8 for t in range(16)])

def certify(w,p,center,carry,target,fixed):
    n,t,h=p.shape
    q=qcoef(w)
    G=w['readout.weight'].T[:,None,:]*q[None]
    Q=2**48
    g=np.rint(G*Q).astype('int64')
    b=np.array([round(Q*Fr(float(bb))*sum(Fr(float(xx)) for xx in qq))
                for bb,qq in zip(w['readout.bias'],q.T)],dtype='int64')
    radius=2*(t*h+1)
    assert 8*int(max(abs(g).sum((0,1))+abs(b)))<2**63
    sharp=np.zeros((len(fixed),n),bool)
    for start in range(0,n,32):
        sub=slice(start,start+32)
        v=p[sub].transpose(0,2,1)
        # Exact dyadic breakpoints, as in D40.
        frac=[float(z).as_integer_ratio() for z in v.flat]
        den=max(2,max(y for x,y in frac))
        prefixes=np.cumsum(np.array([x*(den//y) for x,y in frac],dtype=object).reshape(v.shape),axis=2)
        base=(prefixes//den).astype('int64')
        rem=prefixes%den
        mid=base+(rem>=den//2)
        z=np.diff(mid,axis=2,prepend=0)
        assert np.array_equal(z,center[sub].transpose(0,2,1))
        jump=(rem[...,None,:]>=rem[...,None]) & (rem[...,None]>0)
        shifted=base[:,:,None,:]+jump
        trains=np.diff(np.concatenate([base[:,:,None,:],shifted],axis=2),axis=3,prepend=0)
        assert ((trains==0)|(trains==1)).all()
        for observed in (center,carry):
            assert (trains==observed[sub].transpose(0,2,1)[:,:,None,:]).all(3).any(2).all()
        contrib=trains@g[None]
        y=target[sub]
        free=(np.take_along_axis(contrib,y[:,None,None,None],axis=3)-contrib).min(axis=2)
        at_center=(z[:,:,None,:]@g[None])[:,:,0,:]
        fixed_diff=np.take_along_axis(at_center,y[:,None,None],axis=2)-at_center
        assert (free<=fixed_diff).all()
        for j,mask in enumerate(fixed):
            best=np.where(mask[None,:,None],fixed_diff,free).sum(axis=1)+b[y,None]-b
            best[np.arange(len(y)),y]=np.iinfo('int64').max
            gap=best.min(axis=1)
            assert (abs(gap)>radius).all(),'unresolved margin'
            sharp[j,sub]=gap>radius
    assert sharp[-1].all() and (sharp>=sharp[0]).all()
    return sharp

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for field in ('weights','split','detected','d40','out'):
        ap.add_argument(field,type=Path)
    args=ap.parse_args()
    assert m.sha(args.d40)=='d8e38601361c54601bca8f7f7c7f05937490415ed007b63af08f46d9669df9d6'
    d40={(int(r['participant']),int(r['seed'])):r for r in load(args.d40)}
    ranks=calibration(HERE/'calibration.csv')
    x,person,_,_,age=stream('detected',args.detected,split(args.split)[1])
    rows=[]
    for s in SEEDS:
        schedule=[(('shared',32,1),np.zeros(32,bool))]
        for (policy,k,rep),mask in masks(s,ranks[s]):
            if k==48 and policy in ('early','sensitivity'):
                assert mask[:32].all() and mask[32:].sum()==16
                schedule.append(((policy,k,rep),mask[32:]))
        schedule.append((('shared',64,1),np.ones(32,bool)))
        w,_=m.weights(s,args.weights)
        p=m.layer(w,m.bits(m.layer(w,x,0),'reset',age,[]),1)
        center=m.bits(p,'reset',age,[])
        carry=m.bits(p,'carry',age,[])
        reference=m.read(w,center).argmax(1)
        sharp=certify(w,p,center,carry,reference,[mask for key,mask in schedule])
        for ((policy,k,rep),mask),cert in zip(schedule,sharp):
            pred=m.read(w,np.where(mask,center,carry)).argmax(1)
            changed=pred!=reference
            assert not (cert&changed).any()
            for i in range(9):
                sub=person==i
                n=int(sub.sum())
                count=int(sum(sub&cert))
                if k==32:
                    assert count==int(d40[i+1,s]['certified'])
                rows.append(dict(participant=i+1,seed=s,policy=policy,reset=k,rep=rep,
                    windows=n,certified=count,changes=int(sum(changed&sub)),
                    on_certified=int(sum(changed&sub&cert)),unresolved=0))
        print(s,'D40 and partial margins verified',flush=True)
    args.out.mkdir(exist_ok=True,parents=True)
    save(args.out/'certificates.csv',rows)

if __name__=='__main__':
    main()
