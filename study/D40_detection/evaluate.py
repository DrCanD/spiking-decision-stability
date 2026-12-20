"""Score the four paired policies and certify the entire last-counter family."""
from detect import HOME,OUT,TEST,write
import numpy as np
import portable as m

def replay(p,carry,age):
    # Independent stepwise counter loop. Reset all new sessions.
    z=np.empty_like(p)
    for i,step in enumerate(age):
        if not carry or step==0:
            u=np.full(p.shape[2],0.5)
        for j in range(p.shape[1]):
            u+=p[i,j]
            z[i,j]=u>=1.
            u-=z[i,j]
    return z

def run():
    a=np.load(OUT/'detected_private.npz')
    x=a['x'].astype('d').repeat(2,axis=1)
    age=a['age']
    y=a['label']
    assert np.array_equal(age,np.concatenate([np.arange(g.stop-g.start) for g in m.groups(a['session'])]))
    assert (np.diff(a['start'])[age[1:]>0]>=128).all()
    rows=[]
    for seed in m.SEEDS:
        w,sha=m.weights(seed)
        tracker=[]
        def enc(p,carry):
            z=m.bits(p,'carry' if carry else 'reset',age,tracker)
            assert np.array_equal(z,replay(p,carry,age))
            return z
        p=m.layer(w,x,0)
        p2=m.layer(w,enc(p,False),1)
        z2=enc(p2,False)
        reset=m.read(w,z2)
        p2alt=m.layer(w,enc(p,True),1)
        logits=dict(reset=reset,first=m.read(w,enc(p2alt,False)),
                    last=m.read(w,enc(p2,True)),both=m.read(w,enc(p2alt,True)))
        assert all(np.isfinite(v).all() for v in logits.values())
        q={k:v.argmax(1) for k,v in logits.items()}
        import os
        if os.environ.get('INDEPENDENT_REPLAY'):
            other=np.load(os.environ['INDEPENDENT_REPLAY'])
            assert np.array_equal(np.stack([q[k] for k in ('reset','last','both')]),other[f'frozen_{seed}'])
        assert all((v[age==0]==q['reset'][age==0]).all() for v in q.values())
        aux,chk=m.certify(w,p2,z2,reset,q['reset'])
        sharp=aux['sharp']
        assert not (sharp & (q['last']!=q['reset'])).any()
        print(seed,chk,min(tracker),flush=True)
        for i,u in enumerate(TEST,1):
            msk=(a['user']==u)
            stable=msk & (y>=0)
            row=dict(participant=i,seed=seed,windows=int(msk.sum()),initial=int((msk&(age==0)).sum()),
                     stable=int(stable.sum()),certified=int((msk&sharp).sum()),
                     certified_stable=int((stable&sharp).sum()))
            for k,v in q.items():
                changed=(v!=q['reset'])
                row[k+'_correct']=int((stable & (v==y)).sum())
                if k!='reset':
                    row[k+'_changes']=int((msk & changed).sum())
                    row[k+'_stable_changes']=int((stable & changed).sum())
                    row[k+'_cert_changes']=int((msk & sharp & changed).sum())
                    row[k+'_gains']=int((stable & changed & (v==y)).sum())
                    row[k+'_losses']=int((stable & changed & (q['reset']==y)).sum())
            rows.append(row)
    write('policies.csv',rows)
    print({k:sum(r[k] for r in rows) for k in rows[0] if k not in ('seed','participant')})
if __name__=='__main__':
    run()
